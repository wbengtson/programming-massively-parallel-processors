# Simple sum in GPUs

On this tutorial, we compare the sum of two vectors on a GPU and on a CPU.

## Running a sum in CPU

```cpp
#include <time.h>
#include <stdio.h>

void sum_vectors_cpu(float *x, float *y, float *z, int N) {
    for(int i = 0; i < N; i++) {
        z[i] = x[i] + y[i];
    }
}

int main(int argc, char **argv) {
    //Timer timer;
    // either takes the first argument or does a bitwise left shift by 25 bits
    //unsigned int N = (argc > 1)?(atoi(argv[1])):(1 << 25);
    int N=50000000;
    float* x = (float*) malloc(N * sizeof(float));
    float* y = (float*) malloc(N * sizeof(float));
    float* z = (float*) malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        x[i] = rand();
        y[i] = rand();
    }
    //startTime(&timer);

    clock_t start,end;
    start = clock();
    sum_vectors_cpu(x, y, z, N);
    end = clock();

    float difference= (((float)end)-((float)start));
    printf("CPU time is %f. seconds", difference/1000000 );

}

```

## Running a sum on a GPU

### Program lifecycle

To run a program, we need to run the following steps:

![Program lifecycle](gpu_cpu.png)

#### Step 1: The code to allocate memory

```cpp
    // 1 - Allocate GPU memory
    float *x_d, *y_d, *z_d;
    // This will allocate N * sizeof float bytes
    // It will change the value of the pointer to the new allocated memory
    // Functions cannot change values provided in parameter thus we provide a point to the value
    // the function expects a pointer to a pointer to void
    cudaMalloc((**void)&x_d, N * sizeof(float));
    cudaMalloc((**void)&y_d, N * sizeof(float));
    cudaMalloc((**void)&z_d, N * sizeof(float));
```

#### Step 2: The code to copy from CPU memory to GPU memory

```cpp
    // 2 - Copy from CPU to GPU
    cudaMemcpy(x_d, x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(y_d, y, N * sizeof(float), cudaMemcpyHostToDevice);
```

#### Step 4: Copying back from GPU to CPU

```cpp
    // 4 - Copy from GPU memory to CPU memory
    cudaMemcpy(z, z_d, N * sizeof(float), cudaMemcpyDeviceToHost);
```

#### Step 5: Freeing GPU memory

```cpp
    // 5 - free memory
    cudaFree(x_d);
    cudaFree(y_d);
    cudaFree(z_d);
```

#### The sum_vectors_gpu function

```cpp
void sum_vectors_gpu(float *x, float *y, float *z, int N) {
    // 1 - Allocate GPU memory
    float *x_d, *y_d, *z_d;
    // This will allocate N * sizeof float bytes
    // It will change the value of the pointer to the new allocated memory
    // Functions cannot change values provided in parameter thus we provide a point to the value
    // the function expects a pointer to a pointer to void
    cudaMalloc((**void)&x_d, N * sizeof(float));
    cudaMalloc((**void)&y_d, N * sizeof(float));
    cudaMalloc((**void)&z_d, N * sizeof(float));

    // 2 - Copy from CPU to GPU
    cudaMemcpy(x_d, x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(y_d, y, N * sizeof(float), cudaMemcpyHostToDevice);

    // 3 - Perform computation on GPU

    // 4 - Copy from GPU memory to CPU memory
    cudaMemcpy(z, z_d, N * sizeof(float), cudaMemcpyDeviceToHost);

    // 5 - free memory
    cudaFree(x_d);
    cudaFree(y_d);
    cudaFree(z_d);

}
```

### Performing step 3

Now that we have the two arrays copied to gpu memory and the memory for the result array allocated, we can now run our sum on gpu. For this we need to understand how threads are organized:

#### Grids, blocks and threads

An array of GPU threads is called a grid.

Two level hierarchy: Threads in a grid are organized in thread blocks.

The number of threads and blocks are defined by the user.

![Threads and blocks](threads_on_gpu.png)

#### Creating blocks

```cpp
    const unsigned int numberThreadsPerBlock = 512;
    const unsigned int numBlocks = (N + 512 - 1) / 512;
```

##### Creating the kernel function

A kernel function is a special kind of function that is designed to run in parallel across many GPU threads at the same time.

On the case of vector addition each thread will do an addition of a value on array x at an index i to a value on array y at the same index and to save that value in the i index of array z.

For this it is important to understand how threads are indexed:

![Thread indexes](threads_indexes.png)

So i is on this case can be calculate with this formula

`i =  blockDim.x * blockIdx.x + threadIdx.x`

Thid diagram shows better how this works:

![Identifying threads](identifying_threads.png)

This is the kernel function:

```cpp
// __global__ indicates that this function is a kernel
// Single Program Multiple Data
__global__ void vecadd_kernel(float *x, float *y, float *z, int N) {
    unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i < N) {
        z[i] = x[i] + y[i];
    }
}
```

#### What is **global**?

Global indicates that this is a kernel. Those are the different keywords you can find associated to a function:

| Keyword        | Callable From  | Executed On |
| -------------- | -------------- | ----------- |
| \_\_host\_\_   | Host           | Host        |
| \_\_global\_\_ | Host or Device | Device      |
| \_\_device\_\_ | Device         | Device      |

The keyword host allows to run a function in both host or device. So a function can be annotated with both \_\_host\_\_ and \_\_device\_\_ keywords.

### The whole program

```cpp
#include <time.h>
#include <stdio.h>

void sum_vectors_cpu(float *x, float *y, float *z, int N) {
    clock_t start,end;
    start = clock();
    for(int i = 0; i < N; i++) {
        z[i] = x[i] + y[i];
    }
    end = clock();
    float difference = (((float)end)-((float)start));
    printf("CPU time is %f. seconds", difference/1000000 );
}

// __global__ indicates that this function is a kernel
// Single Program Multiple Data
__global__ void vecadd_kernel(float *x, float *y, float *z, int N) {
    unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i < N) {
        z[i] = x[i] + y[i];
    }
}

void sum_vectors_gpu(float *x, float *y, float *z, int N) {
    // 1 - Allocate GPU memory
    float *x_d, *y_d, *z_d;
    // This will allocate N * sizeof float bytes
    // It will change the value of the pointer to the new allocated memory
    // Functions cannot change values provided in parameter thus we provide a point to the value
    // the function expects a pointer to a pointer to void
    cudaMalloc((void**)&x_d, N * sizeof(float));
    cudaMalloc((void**)&y_d, N * sizeof(float));
    cudaMalloc((void**)&z_d, N * sizeof(float));

    // 2 - Copy from CPU to GPU
    cudaMemcpy(x_d, x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(y_d, y, N * sizeof(float), cudaMemcpyHostToDevice);

    // 3 - Perform computation on GPU
    // declare the number of threads
    // declare the number of blocks
    // Call a GPU kernel function (vecadd_kernel)
    const unsigned int numberThreadsPerBlock = 512;
    const unsigned int numBlocks = (N + 512 - 1) / 512;
    clock_t start,end;
    start = clock();
    vecadd_kernel<<< numBlocks, numberThreadsPerBlock >>>(x_d, y_d, z_d, N);
    // Calls to GPUs are async, so the program continues executing on the CPU. cudaDeviceSynchronize() will stop the execution of the program on the CPU until the execution on the GPU finishes
    cudaError_t err = cudaDeviceSynchronize();
    if(err != cudaSuccess) {
        printf("ERROR");
    }
    end = clock();
    float difference = (((float)end)-((float)start));
    printf("GPU time is %f. seconds", difference/1000000 );

    // 4 - Copy from GPU memory to CPU memory
    cudaMemcpy(z, z_d, N * sizeof(float), cudaMemcpyDeviceToHost);

    // 5 - free memory
    cudaFree(x_d);
    cudaFree(y_d);
    cudaFree(z_d);

}

int main(int argc, char **argv) {
    cudaDeviceSynchronize();
    // either takes the first argument or does a bitwise left shift by 25 bits
    //unsigned int N = (argc > 1)?(atoi(argv[1])):(1 << 25);
    int N=10000000;
    float* x = (float*) malloc(N * sizeof(float));
    float* y = (float*) malloc(N * sizeof(float));
    float* z = (float*) malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        x[i] = rand();
        y[i] = rand();
    }
    sum_vectors_cpu(x, y, z, N);
    sum_vectors_gpu(x, y, z, N);

}
```

## How is compiled?

![Compilation](compilation.png)
