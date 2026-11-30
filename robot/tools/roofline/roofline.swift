// Roofline measurement for the Apple-silicon GPU, including the M5 Neural Accelerators.
//
//   swiftc -O tools/roofline/roofline.swift -o /tmp/roofline && /tmp/roofline [all|bw|peak|launch|sweep|check]
//
// Kernels live in kernels.metal next to this file and are compiled at runtime.
// All times are GPU timestamps (MTLCommandBuffer.gpuStartTime/gpuEndTime) except
// the CPU round-trip launch test, which is wall-clock. Results also go to
// tools/roofline/results/*.json for plotting.

import Foundation
import Metal
import MetalPerformanceShaders

let here = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
var results: [String: Any] = ["device": dev.name]

func log(_ s: String) { print(s); fflush(stdout) }

let lib: MTLLibrary = {
    let src = try! String(contentsOf: here.appendingPathComponent("kernels.metal"), encoding: .utf8)
    let opts = MTLCompileOptions()
    opts.languageVersion = .version4_0
    opts.mathMode = .fast
    do { return try dev.makeLibrary(source: src, options: opts) }
    catch { log("Metal compile failed:\n\(error)"); exit(1) }
}()

func pso(_ name: String) -> MTLComputePipelineState {
    guard let f = lib.makeFunction(name: name) else { fatalError("no function \(name)") }
    return try! dev.makeComputePipelineState(function: f)
}

func buf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared)! }

/// GPU seconds per repetition: `reps` dispatches encoded back to back in one command
/// buffer, best of `trials` (after one warm-up trial).
func gpuTime(reps: Int, trials: Int = 5, _ encode: (MTLComputeCommandEncoder) -> Void) -> (best: Double, median: Double) {
    var ts: [Double] = []
    for t in 0...trials {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        for _ in 0..<reps { encode(enc) }
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        if let e = cb.error { fatalError("GPU error: \(e)") }
        if t > 0 { ts.append((cb.gpuEndTime - cb.gpuStartTime) / Double(reps)) }
    }
    ts.sort()
    return (ts[0], ts[ts.count / 2])
}

func setU32(_ enc: MTLComputeCommandEncoder, _ v: UInt32, _ idx: Int) {
    var x = v; enc.setBytes(&x, length: 4, index: idx)
}

// ---------------------------------------------------------------- bandwidth

func benchBandwidth() {
    log("\n== Memory bandwidth (STREAM-style, float4 grid-stride) ==")
    let read = pso("bw_read"), copy = pso("bw_copy")
    let maxBytes = 1 << 30
    let src = buf(maxBytes), dst = buf(maxBytes)
    memset(src.contents(), 0, maxBytes)
    let out = buf(4 * (1 << 22))
    var rows: [[String: Double]] = []
    // working-set sweep exposes the System Level Cache vs DRAM
    for mb in [4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        let bytes = mb << 20
        let n4 = UInt32(bytes / 16)
        var bestRead = 0.0, bestCopy = 0.0
        for threads in [1 << 15, 1 << 16, 1 << 17, 1 << 18] {
            let r = gpuTime(reps: mb >= 256 ? 5 : 40) { enc in
                enc.setComputePipelineState(read)
                enc.setBuffer(src, offset: 0, index: 0); enc.setBuffer(out, offset: 0, index: 1)
                setU32(enc, n4, 2)
                enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            bestRead = max(bestRead, Double(bytes) / r.best / 1e9)
            let half4 = UInt32(bytes / 32)  // copy moves `bytes` total: half read, half written
            let c = gpuTime(reps: mb >= 256 ? 5 : 40) { enc in
                enc.setComputePipelineState(copy)
                enc.setBuffer(src, offset: 0, index: 0); enc.setBuffer(dst, offset: 0, index: 1)
                setU32(enc, half4, 2)
                enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            bestCopy = max(bestCopy, Double(bytes) / c.best / 1e9)
        }
        log(String(format: "  working set %5d MB   read %7.1f GB/s   copy (r+w) %7.1f GB/s", mb, bestRead, bestCopy))
        rows.append(["MB": Double(mb), "read_GBps": bestRead, "copy_GBps": bestCopy])
    }
    results["bandwidth"] = rows
}

// ---------------------------------------------------------------- compute peaks

func runPeak(_ name: String, threadsPerTG: Int, tgs: Int, flopsPerTGPerIter: Double, iters: UInt32) -> Double {
    let p = pso(name)
    let out = buf(4 * tgs * threadsPerTG)
    let t = gpuTime(reps: 3) { enc in
        enc.setComputePipelineState(p)
        enc.setBuffer(out, offset: 0, index: 0)
        setU32(enc, iters, 1)
        enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threadsPerTG, height: 1, depth: 1))
    }
    return flopsPerTGPerIter * Double(iters) * Double(tgs) / t.best / 1e12
}

func benchPeak() {
    log("\n== Compute peaks (operands on-chip, no DRAM traffic) ==")
    var rows: [String: Double] = [:]
    // scalar FMA: 16 chains x 4 lanes x 2 FLOP per thread-iteration
    for (n, iters) in [("alu_f32", UInt32(4096)), ("alu_f16", UInt32(4096))] {
        var best = 0.0
        for tgs in [640, 2560] {
            best = max(best, runPeak(n, threadsPerTG: 256, tgs: tgs, flopsPerTGPerIter: 256 * 16 * 4 * 2, iters: iters))
        }
        log(String(format: "  %-36@ %7.2f TFLOPS", n as NSString, best)); rows[n] = best
    }
    // simdgroup_matrix: 8 chains x 1024 FLOP per simdgroup-iteration, 8 simdgroups/TG
    for n in ["sgmm_f16_f32acc", "sgmm_f16_f16acc", "sgmm_bf16_f32acc"] {
        var best = 0.0
        for tgs in [320, 1280] {
            best = max(best, runPeak(n, threadsPerTG: 256, tgs: tgs, flopsPerTGPerIter: 8 * 8 * 1024, iters: 2048))
        }
        log(String(format: "  %-36@ %7.2f TFLOPS", n as NSString, best)); rows[n] = best
    }
    // tensor_ops matmul2d (Neural Accelerators)
    let na: [(String, Int, Int, Int, Int)] = [
        ("na_peak_f16_f32acc_32x32x32_sg1", 32, 32, 32, 1),
        ("na_peak_f16_f32acc_64x32x32_sg4", 64, 32, 32, 4),
        ("na_peak_f16_f32acc_64x64x32_sg4", 64, 64, 32, 4),
        ("na_peak_f16_f16acc_64x64x32_sg4", 64, 64, 32, 4),
        ("na_peak_bf16_f32acc_64x64x32_sg4", 64, 64, 32, 4),
        ("na_peak_i8_i32acc_64x64x32_sg4", 64, 64, 32, 4),
    ]
    for (n, m, nn, k, sg) in na {
        var best = 0.0
        for tgs in [160, 640, 2560] {
            best = max(best, runPeak(n, threadsPerTG: sg * 32, tgs: tgs,
                                     flopsPerTGPerIter: 2.0 * Double(m * nn * k), iters: 1024))
        }
        let unit = n.contains("i8") ? "TOPS  " : "TFLOPS"
        log(String(format: "  %-36@ %7.2f %@", n as NSString, best, unit)); rows[n] = best
    }
    // v2: anti-hoisting simdgroup_matrix and register-resident tensor ops
    for n in ["sgmm2_f16_f32acc", "sgmm2_f16_f16acc"] {
        var best = 0.0
        for tgs in [320, 1280] {
            best = max(best, runPeak(n, threadsPerTG: 256, tgs: tgs, flopsPerTGPerIter: 8 * 8 * 1024, iters: 2048))
        }
        log(String(format: "  %-36@ %7.2f TFLOPS", n as NSString, best)); rows[n] = best
    }
    let naReg: [(String, Int, Int, Int, Int)] = [
        ("na_reg_f16_f32acc_16x32x16_sg1", 16, 32, 16, 1),
        ("na_reg_f16_f32acc_32x32x32_sg1", 32, 32, 32, 1),
        ("na_reg_f16_f32acc_16x16x32_sg1", 16, 16, 32, 1),
        ("na_reg_f16_f32acc_32x32x16_sg1", 32, 32, 16, 1),
        ("na_reg_f16_f16acc_32x32x32_sg1", 32, 32, 32, 1),
        ("na_reg_bf16_f32acc_32x32x32_sg1", 32, 32, 32, 1),
        ("na_reg_i8_i32acc_32x32x32_sg1", 32, 32, 32, 1),
    ]
    for (n, m, nn, k, sg) in naReg {
        var best = 0.0
        for tgs in [160, 640, 2560] {
            best = max(best, runPeak(n, threadsPerTG: sg * 32, tgs: tgs,
                                     flopsPerTGPerIter: 2.0 * Double(m * nn * k), iters: 1024))
        }
        let unit = n.contains("i8") ? "TOPS  " : "TFLOPS"
        log(String(format: "  %-36@ %7.2f %@", n as NSString, best, unit)); rows[n] = best
    }
    do {
        var best = 0.0
        for tgs in [640, 2560] {
            best = max(best, runPeak("alu_f32_scalar", threadsPerTG: 256, tgs: tgs, flopsPerTGPerIter: 256 * 32 * 2, iters: 4096))
        }
        log(String(format: "  %-36@ %7.2f TFLOPS", "alu_f32_scalar" as NSString, best)); rows["alu_f32_scalar"] = best
    }
    results["peaks_TFLOPS"] = rows
}

// ---------------------------------------------------------------- launch overhead

func benchLaunch() {
    log("\n== Launch overhead ==")
    let p = pso("empty_kernel"), out = buf(16)
    let enc1 = { (enc: MTLComputeCommandEncoder) in
        enc.setComputePipelineState(p); enc.setBuffer(out, offset: 0, index: 0)
        enc.dispatchThreads(MTLSize(width: 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    let inEncoder = gpuTime(reps: 2000, enc1)
    // one dispatch per command buffer, commit + wait each: what an eager framework pays at a sync point
    var wall: [Double] = []
    for i in 0..<300 {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let cb = queue.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
        enc1(e); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        if i >= 20 { wall.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e3) }
    }
    wall.sort()
    log(String(format: "  back-to-back dispatches in one encoder (GPU):  %.2f us / kernel", inEncoder.best * 1e6))
    log(String(format: "  commit+wait round trip per kernel (CPU wall):   median %.1f us, p10 %.1f us",
               wall[wall.count / 2], wall[wall.count / 10]))
    results["launch_us"] = ["in_encoder_gpu": inEncoder.best * 1e6, "roundtrip_median": wall[wall.count / 2]]
}

// ---------------------------------------------------------------- correctness

func checkGemm() -> Bool {
    log("\n== GEMM correctness (matmul2d vs CPU) ==")
    let M = 100, N = 136, K = 88
    let A = buf(M * K * 2), B = buf(K * N * 2), C = buf(M * N * 2)
    let a = A.contents().bindMemory(to: Float16.self, capacity: M * K)
    let b = B.contents().bindMemory(to: Float16.self, capacity: K * N)
    for i in 0..<(M * K) { a[i] = Float16(Float((i * 7) % 17) / 17 - 0.5) }
    for i in 0..<(K * N) { b[i] = Float16(Float((i * 3) % 13) / 13 - 0.5) }
    var ok = true
    for (name, tm, tn, sg) in gemmKernels {
        memset(C.contents(), 0, M * N * 2)
        let p = pso(name)
        _ = gpuTime(reps: 1, trials: 1) { enc in
            encodeGemm(enc, p, A, B, C, M, N, K, tm, tn, sg)
        }
        let c = C.contents().bindMemory(to: Float16.self, capacity: M * N)
        var maxErr: Float = 0
        for m in 0..<M { for n in 0..<N {
            var s: Float = 0
            for k in 0..<K { s += Float(a[m * K + k]) * Float(b[k * N + n]) }
            maxErr = max(maxErr, abs(s - Float(c[m * N + n])))
        } }
        log(String(format: "  %-18@ max |err| = %.4f %@", name as NSString, maxErr, maxErr < 0.05 ? "ok" : "WRONG"))
        ok = ok && maxErr < 0.05
    }
    return ok
}

// ---------------------------------------------------------------- token sweep

let gemmKernels: [(String, Int, Int, Int)] = [
    ("gemm_8x128_sg1", 8, 128, 1), ("gemm_16x64_sg1", 16, 64, 1), ("gemm_32x64_sg2", 32, 64, 2),
    ("gemm_64x32_sg4", 64, 32, 4), ("gemm_64x64_sg4", 64, 64, 4),
    ("gemm_128x64_sg4", 128, 64, 4), ("gemm_128x128_sg4", 128, 128, 4),
]

func encodeGemm(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ A: MTLBuffer, _ B: MTLBuffer,
                _ C: MTLBuffer, _ M: Int, _ N: Int, _ K: Int, _ tm: Int, _ tn: Int, _ sg: Int) {
    enc.setComputePipelineState(p)
    enc.setBuffer(A, offset: 0, index: 0); enc.setBuffer(B, offset: 0, index: 1); enc.setBuffer(C, offset: 0, index: 2)
    var mnk = SIMD4<Int32>(Int32(M), Int32(N), Int32(K), 0)
    enc.setBytes(&mnk, length: 16, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 32 * sg, height: 1, depth: 1))
}

func benchSweep() {
    log("\n== Linear-layer sweep: Y[T,N] = X[T,K] W[K,N], FP16, weights cold in DRAM ==")
    // Shapes from Evo-1: Qwen2.5-0.5B (d=896, MLP 4864) and InternViT-300M (d=1024, MLP 4096).
    let shapes: [(String, Int, Int)] = [("qwen_mlp_up 896x4864", 896, 4864),
                                        ("qwen_mlp_down 4864x896", 4864, 896),
                                        ("vit_mlp_up 1024x4096", 1024, 4096),
                                        ("square 4096x4096", 4096, 4096)]
    let Ts = [1, 2, 4, 8, 16, 32, 50, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096]
    let gemv = pso("gemv_rows")
    let psos = gemmKernels.map { pso($0.0) }
    // Rotate through enough weight copies that each rep reads its W from DRAM, not the SLC.
    let copies = 8
    var out: [[String: Any]] = []
    for (label, K, N) in shapes {
        log("\n  \(label)")
        log("     T   best kernel          time(us)   TFLOPS   eff GB/s   FLOP/byte")
        let Ws = (0..<copies).map { _ in buf(K * N * 2) }
        for w in Ws { memset(w.contents(), 0, K * N * 2) }
        let A = buf(4096 * K * 2), C = buf(4096 * N * 2)
        memset(A.contents(), 0, 4096 * K * 2)
        for T in Ts {
            var bestT = Double.infinity, bestName = ""
            var cands: [(String, (MTLComputeCommandEncoder, MTLBuffer) -> Void)] = []
            for (i, (name, tm, tn, sg)) in gemmKernels.enumerated() {
                cands.append((name, { enc, W in encodeGemm(enc, psos[i], A, W, C, T, N, K, tm, tn, sg) }))
            }
            if T <= 8 {
                cands.append(("gemv_rows", { enc, W in
                    enc.setComputePipelineState(gemv)
                    enc.setBuffer(A, offset: 0, index: 0); enc.setBuffer(W, offset: 0, index: 1); enc.setBuffer(C, offset: 0, index: 2)
                    var mnk = SIMD4<Int32>(Int32(T), Int32(N), Int32(K), 0); enc.setBytes(&mnk, length: 16, index: 3)
                    enc.dispatchThreads(MTLSize(width: N / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                }))
            }
            for (name, f) in cands {
                var k = 0
                let reps = 4 * copies
                let t = gpuTime(reps: reps) { enc in f(enc, Ws[k % copies]); k += 1 }
                if t.best < bestT { bestT = t.best; bestName = name }
            }
            let flops = 2.0 * Double(T) * Double(K) * Double(N)
            let bytes = 2.0 * Double(T * K + K * N + T * N)
            log(String(format: "  %5d   %-18@ %9.1f  %7.2f   %8.1f   %8.1f", T, bestName as NSString, bestT * 1e6,
                       flops / bestT / 1e12, bytes / bestT / 1e9, flops / bytes))
            out.append(["shape": label, "K": K, "N": N, "T": T, "kernel": bestName, "us": bestT * 1e6,
                        "TFLOPS": flops / bestT / 1e12, "GBps": bytes / bestT / 1e9, "intensity": flops / bytes])
        }
    }
    results["sweep"] = out
}

// ---------------------------------------------------------------- MPS reference (what MPS GEMM gets)

func benchMPS() {
    log("\n== MPSMatrixMultiplication FP16 reference ==")
    var rows: [[String: Double]] = []
    for (T, K, N) in [(4096, 4096, 4096), (2048, 896, 4864), (512, 896, 4864), (50, 896, 4864)] {
        let A = buf(T * K * 2), B = buf(K * N * 2), C = buf(T * N * 2)
        let dA = MPSMatrixDescriptor(rows: T, columns: K, rowBytes: K * 2, dataType: .float16)
        let dB = MPSMatrixDescriptor(rows: K, columns: N, rowBytes: N * 2, dataType: .float16)
        let dC = MPSMatrixDescriptor(rows: T, columns: N, rowBytes: N * 2, dataType: .float16)
        let mA = MPSMatrix(buffer: A, descriptor: dA), mB = MPSMatrix(buffer: B, descriptor: dB), mC = MPSMatrix(buffer: C, descriptor: dC)
        let mm = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false,
                                         resultRows: T, resultColumns: N, interiorColumns: K, alpha: 1, beta: 0)
        var best = Double.infinity
        for t in 0..<6 {
            let cb = queue.makeCommandBuffer()!
            for _ in 0..<20 { mm.encode(commandBuffer: cb, leftMatrix: mA, rightMatrix: mB, resultMatrix: mC) }
            cb.commit(); cb.waitUntilCompleted()
            if t > 0 { best = min(best, (cb.gpuEndTime - cb.gpuStartTime) / 20) }
        }
        let tf = 2.0 * Double(T * K * N) / best / 1e12
        log(String(format: "  T=%5d K=%5d N=%5d   %8.1f us   %6.2f TFLOPS", T, K, N, best * 1e6, tf))
        rows.append(["T": Double(T), "K": Double(K), "N": Double(N), "us": best * 1e6, "TFLOPS": tf])
    }
    results["mps"] = rows
}

// ---------------------------------------------------------------- sustained load (throttling)

func benchSustain(seconds: Double = 10) {
    log("\n== Sustained tensor-op load (na_reg_f16_f32acc_32x32x32), TFLOPS per ~0.5 s ==")
    let p = pso("na_reg_f16_f32acc_32x32x32_sg1"), tgs = 2560, iters: UInt32 = 1024
    let out = buf(4 * tgs * 32)
    let flopsPerDispatch = 2.0 * 32 * 32 * 32 * Double(iters) * Double(tgs)
    var series: [Double] = []
    let t0 = Date()
    while Date().timeIntervalSince(t0) < seconds {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        for _ in 0..<40 {
            enc.setComputePipelineState(p); enc.setBuffer(out, offset: 0, index: 0); setU32(enc, iters, 1)
            enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        let tf = 40 * flopsPerDispatch / (cb.gpuEndTime - cb.gpuStartTime) / 1e12
        series.append(tf)
        log(String(format: "  t=%5.1f s  %6.2f TFLOPS", Date().timeIntervalSince(t0), tf))
    }
    results["sustain_TFLOPS"] = series
}

func powerState() -> String {
    let p = Process(); p.executableURL = URL(fileURLWithPath: "/usr/bin/pmset"); p.arguments = ["-g", "batt"]
    let pipe = Pipe(); p.standardOutput = pipe; try? p.run(); p.waitUntilExit()
    let batt = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
    let q = Process(); q.executableURL = URL(fileURLWithPath: "/usr/bin/pmset"); q.arguments = ["-g"]
    let pipe2 = Pipe(); q.standardOutput = pipe2; try? q.run(); q.waitUntilExit()
    let g = String(data: pipe2.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
    let mode = g.split(separator: "\n").filter { $0.contains("powermode") || $0.contains("lowpowermode") }.joined(separator: "; ")
    return (batt.split(separator: "\n").prefix(2).joined(separator: " | ") + " | " + mode)
        .replacingOccurrences(of: "\t", with: " ")
}

// ---------------------------------------------------------------- main

let mode = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "all"
let power = powerState(); results["power"] = power
log("Power: \(power)")
log("Device: \(dev.name)   maxThreadsPerTG \(dev.maxThreadsPerThreadgroup.width)   recommendedWorkingSet \(dev.recommendedMaxWorkingSetSize >> 30) GB")
if mode == "check" || mode == "all" { if !checkGemm() { log("GEMM layout wrong; stopping"); exit(1) } }
if mode == "bw" || mode == "all" { benchBandwidth() }
if mode == "peak" || mode == "all" { benchPeak() }
if mode == "launch" || mode == "all" { benchLaunch() }
if mode == "mps" || mode == "all" { benchMPS() }
if mode == "sweep" || mode == "all" { benchSweep() }
if mode == "sustain" || mode == "all" { benchSustain() }

let resDir = here.appendingPathComponent("results")
try? FileManager.default.createDirectory(at: resDir, withIntermediateDirectories: true)
let data = try! JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
try! data.write(to: resDir.appendingPathComponent("\(mode).json"))
log("\nwrote \(resDir.path)/\(mode).json")
