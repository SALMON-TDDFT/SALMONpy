#include <stdint.h>
#include <sys/resource.h>
int64_t peak_bytes(void) {
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u)) return -1;
#ifdef __APPLE__
    return u.ru_maxrss;
#else
    return (int64_t)u.ru_maxrss * 1024;
#endif
}
