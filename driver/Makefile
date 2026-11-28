obj-m += tinynpu_drv.o

tinynpu_drv-objs := src/tinynpu_drv.o

ccflags-y += -I$(src)/uapi

KDIR ?= /lib/modules/$(shell uname -r)/build
PWD  := $(shell pwd)

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean