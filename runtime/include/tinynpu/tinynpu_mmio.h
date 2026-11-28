#ifndef TINYNPU_MMIO_H
#define TINYNPU_MMIO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C"{
#endif

struct tinynpu_dev{
	volatile uint32_t *regs;
};

int tinynpu_open(struct tinynpu_dev *dev);
int tinynpu_mul(struct tinynpu_dev *dev, uint32_t a, uint32_t b, uint32_t *result);
void tinynpu_close(struct tinynpu_dev *dev);

#ifdef __cplusplus
}
#endif

#endif