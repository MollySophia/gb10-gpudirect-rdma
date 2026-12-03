# SPDX-License-Identifier: MIT OR GPL-2.0-only
obj-m += gb10_p2p.o

NVIDIA_SRC ?= /usr/src/nvidia-580.178.04
ccflags-y += -I$(NVIDIA_SRC) -I$(NVIDIA_SRC)/nvidia -I$(NVIDIA_SRC)/common/inc
ccflags-y += -DNV_KERNEL_INTERFACE_LAYER -DNVRM -DNV_VERSION_STRING=\"580.178.04\"
ccflags-y += -Wno-unused-function -fno-strict-aliasing

KDIR := /lib/modules/$(shell uname -r)/build
KBUILD_EXTRA_SYMBOLS ?= $(NVIDIA_SRC)/Module.symvers

.PHONY: all clean
all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) KBUILD_EXTRA_SYMBOLS=$(KBUILD_EXTRA_SYMBOLS) modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
