// User-space LD_PRELOAD helper enforcing uniform POSIX_FADV_RANDOM or POSIX_FADV_NORMAL
// across storage libraries during cold-cache evaluation.
// Controlled by COTILE_FORCE_FADVISE=random|normal and optional COTILE_FADVISE_PREFIX=<mount>.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int get_force_mode(void) {
    const char* v = getenv("COTILE_FORCE_FADVISE");
    if (!v || !v[0]) return 0;
    if (strcmp(v, "random") == 0) return 1;
    if (strcmp(v, "normal") == 0) return 2;
    return 0;
}

static void maybe_advise(int fd, const char* path) {
    if (fd < 0 || !path) return;
    int mode = get_force_mode();
    if (mode == 0) return;
    const char* prefix = getenv("COTILE_FADVISE_PREFIX");
    if (prefix && prefix[0]) {
        if (strncmp(path, prefix, strlen(prefix)) != 0) return;
    }
    if (strstr(path, "scrub") != NULL) return;
    posix_fadvise(fd, 0, 0, (mode == 1) ? POSIX_FADV_RANDOM : POSIX_FADV_NORMAL);
}

int open(const char* pathname, int flags, ...) {
    static int (*real_open)(const char*, int, ...) = NULL;
    if (!real_open) real_open = dlsym(RTLD_NEXT, "open");
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = (flags & O_CREAT) ? real_open(pathname, flags, mode) : real_open(pathname, flags);
    maybe_advise(fd, pathname);
    return fd;
}

int open64(const char* pathname, int flags, ...) {
    static int (*real_open64)(const char*, int, ...) = NULL;
    if (!real_open64) real_open64 = dlsym(RTLD_NEXT, "open64");
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = (flags & O_CREAT) ? real_open64(pathname, flags, mode) : real_open64(pathname, flags);
    maybe_advise(fd, pathname);
    return fd;
}

int openat(int dirfd, const char* pathname, int flags, ...) {
    static int (*real_openat)(int, const char*, int, ...) = NULL;
    if (!real_openat) real_openat = dlsym(RTLD_NEXT, "openat");
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = (flags & O_CREAT) ? real_openat(dirfd, pathname, flags, mode) : real_openat(dirfd, pathname, flags);
    maybe_advise(fd, pathname);
    return fd;
}

int openat64(int dirfd, const char* pathname, int flags, ...) {
    static int (*real_openat64)(int, const char*, int, ...) = NULL;
    if (!real_openat64) real_openat64 = dlsym(RTLD_NEXT, "openat64");
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = (flags & O_CREAT) ? real_openat64(dirfd, pathname, flags, mode) : real_openat64(dirfd, pathname, flags);
    maybe_advise(fd, pathname);
    return fd;
}

FILE* fopen(const char* pathname, const char* mode) {
    static FILE* (*real_fopen)(const char*, const char*) = NULL;
    if (!real_fopen) real_fopen = dlsym(RTLD_NEXT, "fopen");
    FILE* fp = real_fopen(pathname, mode);
    if (fp) maybe_advise(fileno(fp), pathname);
    return fp;
}

FILE* fopen64(const char* pathname, const char* mode) {
    static FILE* (*real_fopen64)(const char*, const char*) = NULL;
    if (!real_fopen64) real_fopen64 = dlsym(RTLD_NEXT, "fopen64");
    FILE* fp = real_fopen64(pathname, mode);
    if (fp) maybe_advise(fileno(fp), pathname);
    return fp;
}
