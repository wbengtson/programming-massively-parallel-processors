#include <time.h>
#include <stdio.h>
#include <math.h>
#include <random>

__global__ void blurImage_kernel(unsigned char *image, unsigned char *blurred, unsigned int width, unsigned int height, int blurRadius)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    // rows are contigous in memory
    if (row < height && column < width)
    {
        unsigned int average = 0;
        unsigned int numberOfPixels = 0;
        for (int inRow = row - blurRadius; inRow < row + blurRadius + 1; inRow++)
        {
            for (int inCol = column - blurRadius; inCol < column + blurRadius + 1; inCol++)
            {
                if (inRow >= 0 && inRow < height && inCol >= 0 && inCol < width)
                {
                    average += image[inRow * width + inCol];
                    numberOfPixels += 1;
                }
            }
        }
        blurred[row * width + column] = (unsigned char)(average / numberOfPixels);
    }
}

void blurImage_gpu(unsigned char *image, unsigned char *blurred, unsigned int width, unsigned int height)
{
    clock_t start_malloc = clock();
    unsigned char *image_d, *blurred_d;
    cudaMalloc((void **)&image_d, width * height * sizeof(unsigned char));
    cudaMalloc((void **)&blurred_d, width * height * sizeof(unsigned char));

    // This makes the main thread wait until the malloc operations are done
    cudaDeviceSynchronize();
    clock_t end_malloc = clock();
    double elapsed_seconds_cudamalloc = (double)(end_malloc - start_malloc) / CLOCKS_PER_SEC;
    printf("GPU allocation time: %f seconds\n", elapsed_seconds_cudamalloc);

    // Copy data to GPU
    clock_t start_memcpy = clock();
    cudaMemcpy(image_d, image, width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    clock_t end_memcpy = clock();
    double elapsed_seconds_memcpy = (double)(end_memcpy - start_memcpy) / CLOCKS_PER_SEC;
    printf("copy to GPU time: %f seconds\n", elapsed_seconds_memcpy);

    // Blur image
    clock_t start_blurImage = clock();
    dim3 numThreadsPerBlock(32, 32, 1);
    dim3 numBlocks((width + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x, (height + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y);

    blurImage_kernel<<<numBlocks, numThreadsPerBlock>>>(image_d, blurred_d, width, height, 1);
    cudaDeviceSynchronize();
    clock_t end_blurImage = clock();
    double elapsed_seconds_blurImage = (double)(end_blurImage - start_blurImage) / CLOCKS_PER_SEC;
    printf("Blur Image time: %f seconds\n", elapsed_seconds_blurImage);

    clock_t start_memcpy_to_cpu = clock();
    cudaMemcpy(blurred, blurred_d, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    clock_t end_memcpy_to_cpu = clock();
    double elapsed_seconds_memcpy_to_cpu = (double)(end_memcpy_to_cpu - start_memcpy_to_cpu) / CLOCKS_PER_SEC;
    printf("copy to CPU time: %f seconds\n", elapsed_seconds_memcpy_to_cpu);

    cudaFree(image_d);
    cudaFree(blurred_d);
}

int main()
{
    constexpr unsigned int length = 1024;
    unsigned char image[length];
    unsigned char blurred[length] = {};

    std::random_device random_device;
    std::mt19937 generator(random_device());
    std::uniform_int_distribution<unsigned int> distribution(0, 255);

    for (unsigned int i = 0; i < length; ++i)
    {
        image[i] = static_cast<unsigned char>(distribution(generator));
    }

    blurImage_gpu(image, blurred, 32, 32);

    return 0;
}
