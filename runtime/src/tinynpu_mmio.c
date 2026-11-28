#include "tinynpu/tinynpu_mmio.h"
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <stdio.h>
#include <string.h>

#define TINYNPU_BASE_ADDR 0x43C00000UL
#define MAP_SIZE 		  0x1000UL

#define REG_CONTROL        0x00
#define REG_STATUS         0x04
#define REG_VERSION        0x08
#define REG_CONFIG         0x0C
#define REG_INPUT_A        0x10
#define REG_INPUT_B 	   0x14
#define REG_RESULT    	   0x18

#define CONTROL_START      0x00000001
#define CONTROL_CLEAR_DONE 0x00000002

#define STATUS_BUSY        0x00000001
#define STATUS_DONE        0x00000002
#define STATUS_ERROR       0x00000004

static void write_reg(struct tinynpu_dev *dev, uint32_t offset, uint32_t value)
{
    dev->regs[offset / 4] = value;
}

static uint32_t read_reg(struct tinynpu_dev *dev, uint32_t offset)
{
    return dev->regs[offset / 4];
}

int tinynpu_open(struct tinynpu_dev *dev)
{
    int mem_fd;
    void *mapped;

    if (!dev || dev->regs)
        return -1;

    mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (mem_fd < 0) {
        fprintf(stderr, "Failed to open /dev/mem: %s\n", strerror(errno));
        return -1;
    }

    mapped = mmap(NULL, MAP_SIZE, PROT_READ | PROT_WRITE,
                  MAP_SHARED, mem_fd, TINYNPU_BASE_ADDR);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "mmap failed: %s\n", strerror(errno));
        close(mem_fd);
        return -1;
    }

    dev->regs = mapped;
    close(mem_fd);
    return 0;
}

int tinynpu_mul(struct tinynpu_dev *dev, uint32_t a, uint32_t b,
                uint32_t *result)
{
    unsigned int i;
    uint32_t status;
    uint32_t value;

    if (!dev || !dev->regs || !result)
        return -EINVAL;

    if (read_reg(dev, REG_STATUS) & STATUS_BUSY)
        return -EBUSY;

    write_reg(dev, REG_INPUT_A, a);
    write_reg(dev, REG_INPUT_B, b);
    write_reg(dev, REG_CONTROL, CONTROL_START);

    for (i = 0; i < 100000; ++i) {
        status = read_reg(dev, REG_STATUS);

        if (status & STATUS_ERROR)
            return -EIO;

        if (!(status & STATUS_DONE))
            continue;

        value = read_reg(dev, REG_RESULT);
        write_reg(dev, REG_CONTROL, CONTROL_CLEAR_DONE);

        if (read_reg(dev, REG_STATUS) & STATUS_DONE)
            return -EIO;

        *result = value;
        return 0;
    }

    return -ETIMEDOUT;
}

void tinynpu_close(struct tinynpu_dev *dev)
{
    if (!dev || !dev->regs)
        return;

    if (munmap((void *)dev->regs, MAP_SIZE) == -1) {
        perror("tinynpu_close: munmap");
        return;
    }

    dev->regs = NULL;
}
