# GPU probe: device, and Float64 GEMM throughput for the covariance shape
# (n × N times N × b), against the CPU.
#
#     julia --project=gpu gpu/probe.jl

using CUDA, LinearAlgebra

println(CUDA.versioninfo())
dev = CUDA.device()
println("device: ", CUDA.name(dev), ", memory ", round(CUDA.totalmem(dev) / 2^30; digits = 1), " GiB")

for (n, N, b) in ((22500, 3000, 4096), (100000, 5000, 4096))
    Y = CUDA.rand(Float64, n, N); Yb = CUDA.rand(Float64, b, N)
    C = CUDA.zeros(Float64, n, b)
    mul!(C, Y, Yb'); CUDA.synchronize()
    t = minimum(CUDA.@elapsed(mul!(C, Y, Yb')) for _ in 1:5)
    println("GPU GEMM ($n × $N)·($N × $b): $(round(1e3t; digits = 2)) ms, $(round(2.0 * n * N * b / t / 1e12; digits = 1)) TFLOP/s")
end

BLAS.set_num_threads(16)
Y = rand(22500, 3000); Yb = rand(4096, 3000); C = zeros(22500, 4096)
mul!(C, Y, Yb')
t = minimum(@elapsed(mul!(C, Y, Yb')) for _ in 1:3)
println("CPU GEMM (16 threads): $(round(2.0 * 22500 * 3000 * 4096 / t / 1e12; digits = 2)) TFLOP/s")
