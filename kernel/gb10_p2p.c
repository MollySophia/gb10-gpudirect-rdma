// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/kprobes.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "nv-linux.h"
#include "gb10_uapi.h"

MODULE_IMPORT_NS("DMA_BUF");

struct gb10_peer_mapping {
    struct pci_dev *peer;
    struct sg_table *sgt;
    unsigned int dma_mapped;
};

struct gb10_mapping {
    struct dma_buf *buf;
    struct gb10_peer_mapping peers[2];
    struct mutex lock;
    nvidia_stack_t *sp;
    nv_state_t *nv;
    NvHandle h_client;
    NvHandle h_device;
    NvHandle h_subdevice;
    NvHandle h_memory;
    void *mig_info;
    void *mem_info;
    MemoryArea mem_area;
    NvBool static_phys_addrs;
    u64 gpu_va;
    u64 length;
    int fd;
    bool device_acquired;
    bool client_acquired;
    bool memory_duped;
    bool module_held;
};

struct gb10_rm_api {
    int (*dev_get)(NvU32, nvidia_stack_t *);
    void (*dev_put)(NvU32, nvidia_stack_t *);
    nv_linux_state_t **devices;
    NV_STATUS (*get_client)(nvidia_stack_t *, nv_state_t *, NvHandle, NvHandle,
                            NvU8, NvHandle *, NvHandle *, NvHandle *, void **,
                            NvBool *, NvBool *);
    void (*put_client)(nvidia_stack_t *, nv_state_t *, NvHandle, NvHandle,
                       NvHandle, void *);
    NV_STATUS (*dup_memory)(nvidia_stack_t *, nv_state_t *, NvHandle, NvHandle,
                            NvHandle, NvHandle, void *, NvHandle, NvU64, NvU64,
                            NvHandle *, void **, NvBool *, NvU32 *, NvBool *,
                            nv_memory_type_t *);
    void (*undup_memory)(nvidia_stack_t *, nv_state_t *, NvHandle, NvHandle);
    NV_STATUS (*map_memory)(nvidia_stack_t *, nv_state_t *, NvHandle, NvHandle,
                            MemoryRange, NvU8, void *, NvBool, MemoryArea *);
    void (*unmap_memory)(nvidia_stack_t *, nv_state_t *, NvHandle, NvHandle,
                         NvU8, void *, NvBool, MemoryArea);
    NV_STATUS (*acquire_api)(nvidia_stack_t *);
    NV_STATUS (*release_api)(nvidia_stack_t *);
    NV_STATUS (*acquire_all_gpus)(nvidia_stack_t *);
    NV_STATUS (*release_all_gpus)(nvidia_stack_t *);
};

static struct gb10_rm_api rm;
static struct gb10_mapping *g_map;
static DEFINE_MUTEX(g_map_lock);

static void *gb10_lookup_symbol(const char *name)
{
    static unsigned long (*lookup)(const char *);
    struct kprobe probe = {
        .symbol_name = "kallsyms_lookup_name",
    };

    if (!lookup) {
        if (register_kprobe(&probe))
            return NULL;
        lookup = (void *)probe.addr;
        unregister_kprobe(&probe);
    }
    return (void *)lookup(name);
}

static int gb10_resolve_rm_api(void)
{
#define RESOLVE(member, name) do { \
    rm.member = (void *)gb10_lookup_symbol(name); \
    if (!rm.member) { \
        pr_err("gb10_p2p: symbol not found: %s\n", name); \
        return -ENOENT; \
    } \
} while (0)

    RESOLVE(dev_get, "nvidia_dev_get");
    RESOLVE(dev_put, "nvidia_dev_put");
    RESOLVE(devices, "nv_linux_devices");
    RESOLVE(get_client, "rm_dma_buf_get_client_and_device");
    RESOLVE(put_client, "rm_dma_buf_put_client_and_device");
    RESOLVE(dup_memory, "rm_dma_buf_dup_mem_handle");
    RESOLVE(undup_memory, "rm_dma_buf_undup_mem_handle");
    RESOLVE(map_memory, "rm_dma_buf_map_mem_handle");
    RESOLVE(unmap_memory, "rm_dma_buf_unmap_mem_handle");
    RESOLVE(acquire_api, "rm_acquire_api_lock");
    RESOLVE(release_api, "rm_release_api_lock");
    RESOLVE(acquire_all_gpus, "rm_acquire_all_gpus_lock");
    RESOLVE(release_all_gpus, "rm_release_all_gpus_lock");
#undef RESOLVE
    return 0;
}

static NV_STATUS gb10_lock_rm(struct gb10_mapping *map)
{
    NV_STATUS status;

    status = rm.acquire_api(map->sp);
    if (status != NV_OK)
        return status;
    status = rm.acquire_all_gpus(map->sp);
    if (status != NV_OK) {
        rm.release_api(map->sp);
        return status;
    }
    return NV_OK;
}

static void gb10_unlock_rm(struct gb10_mapping *map)
{
    rm.release_all_gpus(map->sp);
    rm.release_api(map->sp);
}

static void gb10_dma_unmap_peer(struct gb10_peer_mapping *peer)
{
    struct scatterlist *sg;
    unsigned int i;

    if (!peer->sgt)
        return;
    for_each_sg(peer->sgt->sgl, sg, peer->dma_mapped, i) {
        dma_unmap_phys(&peer->peer->dev, sg_dma_address(sg), sg_dma_len(sg),
                       DMA_BIDIRECTIONAL, DMA_ATTR_SKIP_CPU_SYNC);
    }
    peer->dma_mapped = 0;
}

static void gb10_release_resources(struct gb10_mapping *map)
{
    NV_STATUS status;
    unsigned int i;

    for (i = 0; i < ARRAY_SIZE(map->peers); i++) {
        struct gb10_peer_mapping *peer = &map->peers[i];
        gb10_dma_unmap_peer(peer);
        if (peer->sgt) {
            sg_free_table(peer->sgt);
            kfree(peer->sgt);
            peer->sgt = NULL;
        }
        if (peer->peer) {
            pci_dev_put(peer->peer);
            peer->peer = NULL;
        }
    }

    if (map->memory_duped || map->mem_area.pRanges) {
        status = gb10_lock_rm(map);
        if (status == NV_OK) {
            if (map->mem_area.pRanges) {
                rm.unmap_memory(map->sp, map->nv, map->h_client, map->h_memory,
                                NV_DMABUF_EXPORT_MAPPING_TYPE_DEFAULT,
                                map->mem_info, map->static_phys_addrs,
                                map->mem_area);
                map->mem_area.pRanges = NULL;
                map->mem_area.numRanges = 0;
            }
            if (map->memory_duped) {
                rm.undup_memory(map->sp, map->nv, map->h_client, map->h_memory);
                map->memory_duped = false;
            }
            gb10_unlock_rm(map);
        } else {
            pr_err("gb10_p2p: cleanup lock failed: %#x\n", status);
        }
    }

    if (map->client_acquired) {
        rm.put_client(map->sp, map->nv, map->h_client, map->h_device,
                      map->h_subdevice, map->mig_info);
        map->client_acquired = false;
    }
    if (map->device_acquired) {
        rm.dev_put(map->nv->gpu_id, map->sp);
        map->device_acquired = false;
    }
    nv_kmem_cache_free_stack(map->sp);
    map->sp = NULL;
}

static int gb10_dma_map_peer(struct gb10_mapping *map,
                             struct gb10_peer_mapping *peer);

static struct sg_table *gb10_map_attachment(struct dma_buf_attachment *attachment,
                                             enum dma_data_direction direction)
{
    struct gb10_mapping *map = attachment->dmabuf->priv;
    struct gb10_peer_mapping *peer = NULL;
    struct gb10_peer_mapping *unused = NULL;
    unsigned int i;
    int rc = 0;

    mutex_lock(&map->lock);
    for (i = 0; i < ARRAY_SIZE(map->peers); i++) {
        if (map->peers[i].peer == to_pci_dev(attachment->dev)) {
            peer = &map->peers[i];
            break;
        }
        if (!map->peers[i].peer && !unused)
            unused = &map->peers[i];
    }
    if (!peer && unused) {
        peer = unused;
        peer->peer = pci_dev_get(to_pci_dev(attachment->dev));
        rc = gb10_dma_map_peer(map, peer);
        if (rc) {
            gb10_dma_unmap_peer(peer);
            if (peer->sgt) {
                sg_free_table(peer->sgt);
                kfree(peer->sgt);
                peer->sgt = NULL;
            }
            pci_dev_put(peer->peer);
            peer->peer = NULL;
        }
    } else if (!peer) {
        rc = -ENOSPC;
    }
    mutex_unlock(&map->lock);
    return rc ? ERR_PTR(rc) : peer->sgt;
}

static void gb10_unmap_attachment(struct dma_buf_attachment *attachment,
                                  struct sg_table *sgt,
                                  enum dma_data_direction direction)
{
}

static int gb10_attach(struct dma_buf *buf, struct dma_buf_attachment *attachment)
{
    return 0;
}

static void gb10_detach(struct dma_buf *buf, struct dma_buf_attachment *attachment)
{
}

static void gb10_release(struct dma_buf *buf)
{
    struct gb10_mapping *map = buf->priv;

    if (!map)
        return;
    gb10_release_resources(map);
    mutex_lock(&g_map_lock);
    if (g_map == map)
        g_map = NULL;
    mutex_unlock(&g_map_lock);
    kfree(map);
    module_put(THIS_MODULE);
}

static int gb10_pin_attachment(struct dma_buf_attachment *attachment)
{
    return 0;
}

static void gb10_unpin_attachment(struct dma_buf_attachment *attachment)
{
}

static int gb10_mmap(struct dma_buf *buf, struct vm_area_struct *vma)
{
    struct gb10_mapping *map = buf->priv;
    unsigned long address = vma->vm_start;
    u64 offset = (u64)vma->vm_pgoff << PAGE_SHIFT;
    u64 remaining = vma->vm_end - vma->vm_start;
    u64 i;

    vm_flags_set(vma, VM_SHARED | VM_DONTEXPAND | VM_DONTDUMP);
    for (i = 0; i < map->mem_area.numRanges && remaining; i++) {
        MemoryRange *range = &map->mem_area.pRanges[i];
        u64 skip = min(offset, range->size);
        u64 length;
        int rc;

        offset -= skip;
        if (skip == range->size)
            continue;
        length = min(remaining, range->size - skip);
        rc = remap_pfn_range(vma, address, (range->start + skip) >> PAGE_SHIFT,
                             length, vma->vm_page_prot);
        if (rc)
            return rc;
        address += length;
        remaining -= length;
    }
    return remaining ? -EINVAL : 0;
}

static const struct dma_buf_ops gb10_dmabuf_ops = {
    .attach = gb10_attach,
    .detach = gb10_detach,
    .pin = gb10_pin_attachment,
    .unpin = gb10_unpin_attachment,
    .map_dma_buf = gb10_map_attachment,
    .unmap_dma_buf = gb10_unmap_attachment,
    .mmap = gb10_mmap,
    .release = gb10_release,
};

static int gb10_dma_map_peer(struct gb10_mapping *map,
                             struct gb10_peer_mapping *peer)
{
    struct scatterlist *sg;
    u64 i;
    int rc;

    if (!map->mem_area.numRanges || map->mem_area.numRanges > UINT_MAX)
        return -EINVAL;
    peer->sgt = kzalloc(sizeof(*peer->sgt), GFP_KERNEL);
    if (!peer->sgt)
        return -ENOMEM;
    rc = sg_alloc_table(peer->sgt, map->mem_area.numRanges, GFP_KERNEL);
    if (rc)
        return rc;

    for_each_sg(peer->sgt->sgl, sg, map->mem_area.numRanges, i) {
        dma_addr_t dma;
        MemoryRange *range = &map->mem_area.pRanges[i];

        if (!range->size || range->size > UINT_MAX)
            return -EINVAL;
        dma = dma_map_phys(&peer->peer->dev, range->start, range->size,
                           DMA_BIDIRECTIONAL, DMA_ATTR_SKIP_CPU_SYNC);
        if (dma_mapping_error(&peer->peer->dev, dma))
            return -EIO;
        sg_set_page(sg, NULL, range->size, 0);
        sg_dma_address(sg) = dma;
        sg_dma_len(sg) = range->size;
        peer->dma_mapped++;
        if (i == 0 || i + 1 == map->mem_area.numRanges)
            pr_info("gb10_p2p: peer=%s range[%llu] phys=%#llx dma=%#llx size=%#llx\n",
                    pci_name(peer->peer), i, range->start, (u64)dma, range->size);
    }
    return 0;
}

static nv_state_t *gb10_get_nv_state(void)
{
    if (!*rm.devices)
        return NULL;
    return NV_STATE_PTR(*rm.devices);
}

static long gb10_ioctl_map(struct gb10_map_request *req)
{
    struct gb10_mapping *map;
    struct dma_buf *buf;
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    NvBool can_mmap = NV_FALSE;
    NvBool read_only = NV_FALSE;
    NvBool all_gpu_lock_on_dup = NV_FALSE;
    NvU32 cache_type = 0;
    nv_memory_type_t memory_type = NV_MEMORY_TYPE_SYSTEM;
    NV_STATUS status;
    long rc = 0;

    mutex_lock(&g_map_lock);
    if (g_map) {
        mutex_unlock(&g_map_lock);
        return -EBUSY;
    }
    mutex_unlock(&g_map_lock);

    if (!req->length || (req->gpu_va & 0xffff) || (req->length & 0xffff) ||
        !req->client || !req->memory)
        return -EINVAL;

    map = kzalloc(sizeof(*map), GFP_KERNEL);
    if (!map)
        return -ENOMEM;
    map->gpu_va = req->gpu_va;
    map->length = req->length;
    map->fd = -1;
    mutex_init(&map->lock);
    if (!try_module_get(THIS_MODULE)) {
        kfree(map);
        return -EBUSY;
    }
    map->module_held = true;

    rc = nv_kmem_cache_alloc_stack(&map->sp);
    if (rc) {
        req->stage = 1;
        goto err_release;
    }
    map->nv = gb10_get_nv_state();
    if (!map->nv) {
        rc = -ENODEV;
        req->stage = 2;
        goto err_release;
    }
    rc = rm.dev_get(map->nv->gpu_id, map->sp);
    if (rc) {
        req->stage = 3;
        goto err_release;
    }
    map->device_acquired = true;

    map->peers[0].peer = pci_get_domain_bus_and_slot(req->domain, req->bus,
                                                    PCI_DEVFN(req->dev, req->fn));
    if (!map->peers[0].peer) {
        rc = -ENODEV;
        req->stage = 4;
        goto err_release;
    }

    status = rm.get_client(map->sp, map->nv, req->client, req->memory,
                           NV_DMABUF_EXPORT_MAPPING_TYPE_DEFAULT,
                           &map->h_client, &map->h_device, &map->h_subdevice,
                           &map->mig_info, &map->static_phys_addrs,
                           &all_gpu_lock_on_dup);
    if (status != NV_OK) {
        req->stage = 5;
        req->rm_status = status;
        rc = -EIO;
        goto err_release;
    }
    map->client_acquired = true;

    status = gb10_lock_rm(map);
    if (status != NV_OK) {
        req->stage = 6;
        req->rm_status = status;
        rc = -EIO;
        goto err_release;
    }
    status = rm.dup_memory(map->sp, map->nv, req->client, map->h_client,
                           map->h_device, map->h_subdevice, map->mig_info,
                           req->memory, 0, req->length, &map->h_memory,
                           &map->mem_info, &can_mmap, &cache_type, &read_only,
                           &memory_type);
    if (status == NV_OK) {
        map->memory_duped = true;
        status = rm.map_memory(map->sp, map->nv, map->h_client, map->h_memory,
                               mrangeMake(0, req->length),
                               NV_DMABUF_EXPORT_MAPPING_TYPE_DEFAULT,
                               map->mem_info, map->static_phys_addrs,
                               &map->mem_area);
    }
    gb10_unlock_rm(map);
    if (status != NV_OK) {
        req->stage = map->memory_duped ? 8 : 7;
        req->rm_status = status;
        rc = -EIO;
        goto err_release;
    }

    pr_info("gb10_p2p: va=%#llx client=%#x memory=%#x dup=%#x ranges=%llu static=%u type=%u\n",
            map->gpu_va, req->client, req->memory, map->h_memory,
            map->mem_area.numRanges, map->static_phys_addrs, memory_type);

    rc = gb10_dma_map_peer(map, &map->peers[0]);
    if (rc) {
        req->stage = 9;
        goto err_release;
    }

    exp_info.ops = &gb10_dmabuf_ops;
    exp_info.size = map->length;
    exp_info.flags = O_RDWR | O_CLOEXEC;
    exp_info.priv = map;
    exp_info.exp_name = "gb10_p2p";
    buf = dma_buf_export(&exp_info);
    if (IS_ERR(buf)) {
        rc = PTR_ERR(buf);
        req->stage = 10;
        goto err_release;
    }
    map->buf = buf;
    map->fd = dma_buf_fd(buf, O_RDWR | O_CLOEXEC);
    if (map->fd < 0) {
        rc = map->fd;
        req->stage = 11;
        dma_buf_put(buf);
        return rc;
    }

    mutex_lock(&g_map_lock);
    g_map = map;
    mutex_unlock(&g_map_lock);
    req->dma_fd = map->fd;
    req->stage = 0;
    req->rm_status = NV_OK;
    return 0;

err_release:
    gb10_release_resources(map);
    kfree(map);
    module_put(THIS_MODULE);
    return rc;
}

static long gb10_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct gb10_map_request req;
    long rc;

    if (cmd != GB10_IOC_MAP)
        return -ENOTTY;
    if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
        return -EFAULT;
    rc = gb10_ioctl_map(&req);
    if (copy_to_user((void __user *)arg, &req, sizeof(req)))
        return -EFAULT;
    return rc;
}

static const struct file_operations gb10_fops = {
    .owner = THIS_MODULE,
    .unlocked_ioctl = gb10_ioctl,
    .compat_ioctl = gb10_ioctl,
};

static struct miscdevice gb10_dev = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = "gb10_p2p",
    .fops = &gb10_fops,
};

static int __init gb10_init(void)
{
    int rc = gb10_resolve_rm_api();
    if (rc)
        return rc;
    return misc_register(&gb10_dev);
}

static void __exit gb10_exit(void)
{
    misc_deregister(&gb10_dev);
}

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("GB10 RM memdesc/dma-buf probe");
MODULE_AUTHOR("OpenAI");
module_init(gb10_init);
module_exit(gb10_exit);
