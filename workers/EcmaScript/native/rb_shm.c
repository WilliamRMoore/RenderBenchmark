#define NAPI_VERSION 8
#include <node_api.h>

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct RbShmMap {
    void*  ptr;
    size_t size;
} RbShmMap;

static void rb_shm_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)data;
    RbShmMap* map = (RbShmMap*)hint;
    if (map != NULL) {
        if (map->ptr != NULL && map->ptr != MAP_FAILED && map->size > 0) {
            munmap(map->ptr, map->size);
        }
        free(map);
    }
}

static napi_value rb_throw_errno(napi_env env, const char* prefix, int err) {
    char msg[256];
    snprintf(msg, sizeof(msg), "%s: %s (errno=%d)", prefix, strerror(err), err);
    napi_throw_error(env, NULL, msg);
    return NULL;
}

/*
 * openShm(name: string) -> { buffer: ArrayBuffer, size: number, pid: number }
 *
 * Opens an existing POSIX shared-memory object created by rb_host and exposes
 * it as a zero-copy external ArrayBuffer backed directly by mmap().
 */
static napi_value rb_open_shm(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_get_cb_info(env, info, &argc, args, NULL, NULL);

    if (argc < 1) {
        napi_throw_type_error(env, NULL, "openShm(name) requires 1 string argument");
        return NULL;
    }

    char shm_name[256];
    size_t name_len = 0;
    if (napi_get_value_string_utf8(env, args[0], shm_name, sizeof(shm_name), &name_len) != napi_ok || name_len == 0) {
        napi_throw_type_error(env, NULL, "openShm(name) expects a non-empty string");
        return NULL;
    }

    int fd = shm_open(shm_name, O_RDWR, 0600);
    if (fd < 0) {
        return rb_throw_errno(env, "shm_open failed", errno);
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int err = errno;
        close(fd);
        return rb_throw_errno(env, "fstat failed", err);
    }

    size_t size = (size_t)st.st_size;
    if (size == 0) {
        close(fd);
        napi_throw_error(env, NULL, "Shared memory region has size 0");
        return NULL;
    }

    void* ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    int mmap_err = errno;
    close(fd); /* Mapping remains valid after close() */

    if (ptr == MAP_FAILED) {
        return rb_throw_errno(env, "mmap failed", mmap_err);
    }

    RbShmMap* map = (RbShmMap*)malloc(sizeof(RbShmMap));
    if (map == NULL) {
        munmap(ptr, size);
        napi_throw_error(env, NULL, "Out of memory allocating RbShmMap");
        return NULL;
    }
    map->ptr = ptr;
    map->size = size;

    napi_value array_buffer;
    if (napi_create_external_arraybuffer(env, ptr, size, rb_shm_finalize, map, &array_buffer) != napi_ok) {
        munmap(ptr, size);
        free(map);
        napi_throw_error(env, NULL, "napi_create_external_arraybuffer failed");
        return NULL;
    }

    napi_value result;
    napi_create_object(env, &result);

    napi_value js_size;
    napi_create_double(env, (double)size, &js_size);

    napi_value js_pid;
    napi_create_uint32(env, (uint32_t)getpid(), &js_pid);

    napi_set_named_property(env, result, "buffer", array_buffer);
    napi_set_named_property(env, result, "size", js_size);
    napi_set_named_property(env, result, "pid", js_pid);

    return result;
}

static napi_value rb_init(napi_env env, napi_value exports) {
    napi_value fn_open;
    napi_create_function(env, "openShm", NAPI_AUTO_LENGTH, rb_open_shm, NULL, &fn_open);
    napi_set_named_property(env, exports, "openShm", fn_open);
    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, rb_init)
