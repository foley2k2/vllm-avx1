// Stub numa.h for builds without NUMA support
#ifndef _NUMA_H
#define _NUMA_H

// Minimal stubs for compilation
#define MAX_NUMNODES 1
#define numnodes_online() 1

static inline int numa_node_of_cpu(int cpu) { return 0; }
static inline void *numa_alloc_onnode(size_t size, int node) { return malloc(size); }
static inline void numa_free(void *mem, size_t size) { free(mem); }
static inline int numa_available(void) { return -1; }

#endif // _NUMA_H
