#include <time.h>
#include <stdio.h>
#include <math.h>
#include <random>

__global__ void rgb2gray_kernel(unsigned char *red, unsigned char *green, unsigned char *blue, unsigned char *gray, unsigned int width, unsigned int height)
{
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int column = blockIdx.x * blockDim.x + threadIdx.x;

    // rows are contigous in memory
    if (row < height && column < width)
    {
        unsigned int index = width * row + column;
        gray[index] = red[index] * 3 / 10 + green[index] * 6 / 10 + blue[index] * 1 / 10;
    }
}

void rgb2gray_gpu(unsigned char *red, unsigned char *green, unsigned char *blue, unsigned char *gray, unsigned int width, unsigned int height)
{
    clock_t start_malloc = clock();
    unsigned char *red_d, *green_d, *blue_d, *gray_d;
    cudaMalloc((void **)&red_d, width * height * sizeof(unsigned char));
    cudaMalloc((void **)&green_d, width * height * sizeof(unsigned char));
    cudaMalloc((void **)&blue_d, width * height * sizeof(unsigned char));
    cudaMalloc((void **)&gray_d, width * height * sizeof(unsigned char));

    // This makes the main thread wait until the malloc operations are done
    cudaDeviceSynchronize();
    clock_t end_malloc = clock();
    double elapsed_seconds_cudamalloc = (double)(end_malloc - start_malloc) / CLOCKS_PER_SEC;
    printf("GPU allocation time: %f seconds\n", elapsed_seconds_cudamalloc);

    // Copy data to GPU
    clock_t start_memcpy = clock();
    cudaMemcpy(red_d, red, width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(green_d, green, width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(blue_d, blue, width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    clock_t end_memcpy = clock();
    double elapsed_seconds_memcpy = (double)(end_memcpy - start_memcpy) / CLOCKS_PER_SEC;
    printf("copy to GPU time: %f seconds\n", elapsed_seconds_memcpy);

    // Do the transformation from rgb to grayscale
    clock_t start_rgb2gray = clock();
    dim3 numThreadsPerBlock(32, 32, 1);
    dim3 numBlocks((width + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x, (height + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y);

    rgb2gray_kernel<<<numBlocks, numThreadsPerBlock>>>(red_d, green_d, blue_d, gray_d, width, height);
    cudaDeviceSynchronize();
    clock_t end_rgb2gray = clock();
    double elapsed_seconds_rgb2gray = (double)(end_rgb2gray - start_rgb2gray) / CLOCKS_PER_SEC;
    printf("RGB to grayscale time: %f seconds\n", elapsed_seconds_rgb2gray);

    // Copy the grayscale result back to the CPU
    clock_t start_memcpy_to_cpu = clock();
    cudaMemcpy(gray, gray_d, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    clock_t end_memcpy_to_cpu = clock();
    double elapsed_seconds_memcpy_to_cpu = (double)(end_memcpy_to_cpu - start_memcpy_to_cpu) / CLOCKS_PER_SEC;
    printf("copy to CPU time: %f seconds\n", elapsed_seconds_memcpy_to_cpu);
}

int main()
{
    constexpr unsigned int length = 1024;
    unsigned char red[length];
    unsigned char green[length];
    unsigned char blue[length];
    unsigned char gray[1024] = {};

    std::random_device random_device;
    std::mt19937 generator(random_device());
    std::uniform_int_distribution<unsigned int> distribution(0, 255);

    for (unsigned int i = 0; i < length; ++i)
    {
        red[i] = static_cast<unsigned char>(distribution(generator));
        green[i] = static_cast<unsigned char>(distribution(generator));
        blue[i] = static_cast<unsigned char>(distribution(generator));
    }

    rgb2gray_gpu(red, green, blue, gray, 32, 32);

    return 0;
}
