#include <linux/fs.h>
#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/uaccess.h>

#include "tinynpu_ioctl.h"

static long tinynpu_ioctl(
    struct file* file,
    unsigned int cmd,
    unsigned long arg
) {
    switch (cmd) {
        case TINYNPU_IOCTL_REGISTER_BUFFER:
        case TINYNPU_IOCTL_RELEASE_BUFFER:
        case TINYNPU_IOCTL_SUBMIT_GEMM:
        case TINYNPU_IOCTL_WAIT:
            /*
             * 当前阶段只建立 ioctl 入口。
             * 后续再实现 Handle 表、DMA 和 PL 控制。
             */
            return -ENOSYS;

        default:
            return -ENOTTY;
    }
}

static const struct file_operations tinynpu_fops = {
    .owner = THIS_MODULE,
    .unlocked_ioctl = tinynpu_ioctl,
};

static struct miscdevice tinynpu_misc_device = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = "tinynpu0",
    .fops = &tinynpu_fops,
    .mode = 0660,
};

static int __init tinynpu_init(void) {
    const int result = misc_register(&tinynpu_misc_device);

    if (result != 0) {
        pr_err("tinynpu: failed to register misc device\n");
        return result;
    }

    pr_info("tinynpu: driver loaded\n");
    return 0;
}

static void __exit tinynpu_exit(void) {
    misc_deregister(&tinynpu_misc_device);
    pr_info("tinynpu: driver unloaded\n");
}

module_init(tinynpu_init);
module_exit(tinynpu_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("SpiderGO");
MODULE_DESCRIPTION("TinyNPU runtime driver skeleton");