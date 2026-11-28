#include "tinynpu/tinynpu_mmio.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>

static bool check_mul(tinynpu_dev& dev, std::uint32_t a,
                      std::uint32_t b, std::uint32_t expected)
{
    std::uint32_t result = 0;
    const int rc = tinynpu_mul(&dev, a, b, &result);

    if (rc != 0) {
        std::cerr << "tinynpu_mul failed: rc=" << rc << '\n';
        return false;
    }

    std::cout << a << " x " << b << ": result=" << result
              << ", expected=" << expected << '\n';
    return result == expected;
}

int main()
{
    tinynpu_dev dev{};
    if (tinynpu_open(&dev) != 0)
        return EXIT_FAILURE;

    const bool ok = check_mul(dev, 100, 20, 2000)
                 && check_mul(dev, 2, 4, 8);

    tinynpu_close(&dev);
    std::cout << "FPGA MMIO smoke: " << (ok ? "PASS" : "FAIL") << '\n';
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}