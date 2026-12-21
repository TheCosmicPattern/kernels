/* Shared file I/O for the CLI and measurement tools. POSIX, Apache-2.0.
 * Public computation headers remain independent of file I/O and allocation. */
#ifndef KERNEL_TENSOR_FILE_H
#define KERNEL_TENSOR_FILE_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <errno.h>
#include <string.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "safetensors_locate.h"

/* Parse the complete unsigned decimal count used by the measurement tools. */
static inline int kernel_count_arg(const char *text, size_t *value) {
    if (*text == '+') ++text;
    if (*text < '0' || *text > '9') return 0;
    char *end;
    errno = 0;
    uintmax_t count = strtoumax(text, &end, 10);
    if (*end || errno == ERANGE || count > SIZE_MAX) return 0;
    *value = (size_t)count;
    return 1;
}

typedef struct {
    const uint8_t *bytes;
    size_t length;
    dev_t device;
    ino_t inode;
} kernel_file;

static inline int kernel_file_open(const char *path, kernel_file *file) {
    file->bytes = NULL;
    file->length = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat info;
    if (fstat(fd,&info) || info.st_size <= 0 ||
        (uintmax_t)info.st_size > SIZE_MAX || !S_ISREG(info.st_mode)) {
        close(fd);
        return 0;
    }
    size_t n = (size_t)info.st_size;
    void *map = mmap(NULL,n,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if (map == MAP_FAILED) return 0;
    file->bytes = map;
    file->length = n;
    file->device = info.st_dev;
    file->inode = info.st_ino;
    return 1;
}

static inline void kernel_file_close(kernel_file *file) {
    if (file->bytes) munmap((void *)file->bytes,file->length);
    file->bytes = NULL;
    file->length = 0;
}

/* Host-independent interpretation of the file's little-endian BF16 words. */
static inline uint16_t kernel_read_bf16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t kernel_read_f32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Prefer an explicit output head, then tied token embeddings. Match keys. */
static inline uint16_t *kernel_load_matrix(const char *path, size_t *rows, size_t *cols) {
    kernel_file file;
    if (!kernel_file_open(path,&file)) return NULL;
    static const char *names[] = {"lm_head.weight","model.embed_tokens.weight"};
    uint16_t *weights = NULL;
    for (unsigned i = 0; i < 2; ++i) {
        st_tensor tensor;
        st_status_t status = st_locate(file.bytes,file.length,names[i],strlen(names[i]),&tensor);
        if (status == ST_NOT_FOUND) continue;
        if (status != ST_OK || tensor.dtype != ST_DTYPE_BF16 || tensor.rank != 2 ||
            !tensor.shape[0] || !tensor.shape[1] || tensor.shape[0] > UINT32_MAX ||
            tensor.shape[0] > SIZE_MAX / 80 || tensor.shape[1] > SIZE_MAX / 8)
            break;
        size_t bytes = (size_t)(tensor.end-tensor.begin);
        weights = malloc(bytes);
        if (!weights) break;
        for (size_t j = 0; j < bytes/2; ++j)
            weights[j] = kernel_read_bf16(file.bytes+(size_t)tensor.begin+2*j);
        *rows = (size_t)tensor.shape[0];
        *cols = (size_t)tensor.shape[1];
        break;
    }
    kernel_file_close(&file);
    return weights;
}

/* Complete, nonempty binary32 rows. The returned allocation holds raw bits. */
static inline uint32_t *kernel_load_inputs(const char *path, size_t width, size_t *rows) {
    kernel_file file;
    if (!width || width > SIZE_MAX/4 || !kernel_file_open(path,&file)) return NULL;
    if (file.length % (4*width)) { kernel_file_close(&file); return NULL; }
    uint32_t *out = malloc(file.length);
    if (out) {
        for (size_t j = 0; j < file.length/4; ++j)
            out[j] = kernel_read_f32(file.bytes+4*j);
        *rows = file.length/(4*width);
    }
    kernel_file_close(&file);
    return out;
}
#endif
