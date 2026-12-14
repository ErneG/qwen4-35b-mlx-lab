import Foundation
import Metal

struct Dimensions { var m: UInt32; var k: UInt32; var n: UInt32 }

struct BenchmarkError: Error, CustomStringConvertible {
    var description: String
    init(_ description: String) { self.description = description }
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count == 6, let m = Int(args[3]), let k = Int(args[4]), let n = Int(args[5]),
          m > 0, k > 0, n > 0, m % 64 == 0, n % 64 == 0, k % 32 == 0,
          max(m, k, n) <= 8192 * 2 else {
        throw BenchmarkError("Usage: tensor_bench LIBRARY fp16|bf16|int8|fp8 M K N")
    }
    let format = args[2]
    guard ["fp16", "bf16", "int8", "fp8"].contains(format) else {
        throw BenchmarkError("Unknown format: \(format)")
    }
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw BenchmarkError("Metal device or command queue is unavailable")
    }
    let lib = try device.makeLibrary(URL: URL(fileURLWithPath: args[1]))
    guard let function = lib.makeFunction(name: "register_\(format)") else {
        throw BenchmarkError("The Metal library has no \(format) function")
    }
    let pipeline = try device.makeComputePipelineState(function: function)
    let inputBytes = (format == "int8" || format == "fp8") ? 1 : 2
    let outputBytes = format == "int8" ? 4 : 2
    guard let a = device.makeBuffer(length: m * k * inputBytes),
          let b = device.makeBuffer(length: n * k * inputBytes),
          let c = device.makeBuffer(length: m * n * outputBytes) else {
        throw BenchmarkError("Metal buffer allocation failed")
    }
    let fp8: [UInt8] = [0xc4, 0xc0, 0xb8, 0x00, 0x38, 0x40, 0x44]
    let half = (-3...3).map { Float16($0).bitPattern }
    let bf16 = (-3...3).map { UInt16(Float($0).bitPattern >> 16) }
    func input(_ i: Int, _ salt: Int) -> Int {
        return Int((UInt32(i).multipliedReportingOverflow(by: 747796405).partialValue ^
                    UInt32(salt)).quotientAndRemainder(dividingBy: 7).remainder) - 3
    }
    func fill(_ buffer: MTLBuffer, _ count: Int, _ salt: Int) {
        if format == "int8" {
            let ptr = buffer.contents().bindMemory(to: Int8.self, capacity: count)
            for i in 0..<count { ptr[i] = Int8(input(i, salt)) }
        } else if format == "fp8" {
            let ptr = buffer.contents().bindMemory(to: UInt8.self, capacity: count)
            for i in 0..<count { ptr[i] = fp8[input(i, salt) + 3] }
        } else {
            let values = format == "fp16" ? half : bf16
            let ptr = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
            for i in 0..<count { ptr[i] = values[input(i, salt) + 3] }
        }
    }
    fill(a, m * k, 655)
    fill(b, n * k, 654)
    memset(c.contents(), 0, c.length)
    let descriptor = MTLCommandBufferDescriptor()
    descriptor.errorOptions = .encoderExecutionStatus
    var dimensions = Dimensions(m: UInt32(m), k: UInt32(k), n: UInt32(n))
    var rates = [Double]()
    var wallRates = [Double]()
    let operations = 2 * Double(m) * Double(n) * Double(k) / 1e12
    for i in 0..<6 {
        let start = DispatchTime.now().uptimeNanoseconds
        guard let command = queue.makeCommandBuffer(descriptor: descriptor),
              let encoder = command.makeComputeCommandEncoder() else {
            throw BenchmarkError("Metal command or encoder allocation failed")
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(a, offset: 0, index: 0)
        encoder.setBuffer(b, offset: 0, index: 1)
        encoder.setBuffer(c, offset: 0, index: 2)
        encoder.setBytes(&dimensions, length: MemoryLayout<Dimensions>.stride, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: n / 64, height: m / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
        let completed = DispatchSemaphore(value: 0)
        command.addCompletedHandler { _ in completed.signal() }
        command.commit()
        if completed.wait(timeout: .now() + 10) == .timedOut {
            throw BenchmarkError("Metal command did not finish in 10 s")
        }
        if command.status != .completed {
            throw BenchmarkError("Metal command failed: \(String(describing: command.error))")
        }
        let seconds = command.gpuEndTime - command.gpuStartTime
        let wall = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        if i > 0 {
            rates.append(operations / seconds)
            wallRates.append(operations / wall)
        }
    }
    var maxError: Float = 0
    for i in 0..<25 {
        let row = (i * 47) % m
        let col = (i * 61) % n
        var expected = 0
        for j in 0..<k { expected += input(row * k + j, 655) * input(col * k + j, 654) }
        let output = row * n + col
        let value: Float
        if format == "int8" {
            value = Float(c.contents().bindMemory(to: Int32.self, capacity: m * n)[output])
        } else {
            let bits = c.contents().bindMemory(to: UInt16.self, capacity: m * n)[output]
            value = format == "bf16" ? Float(bitPattern: UInt32(bits) << 16) : Float(Float16(bitPattern: bits))
        }
        let tolerance = format == "bf16" ? max(1, abs(Float(expected)) / 256) : max(1, abs(Float(expected)) / 1024)
        let error = abs(value - Float(expected))
        if !value.isFinite || error > (format == "int8" ? 0 : tolerance) {
            throw BenchmarkError("Output differs at [\(row),\(col)]: \(value) vs \(expected)")
        }
        maxError = max(maxError, error)
    }
    let result: [String: Any] = ["format": format, "shape_mkn": [m, k, n],
                                 "samples": rates, "wall_samples": wallRates,
                                 "max_abs_reference_error": maxError]
    let json = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
    print(String(decoding: json, as: UTF8.self))
}

do { try run() }
catch { fputs("\(error)\n", stderr); exit(1) }
