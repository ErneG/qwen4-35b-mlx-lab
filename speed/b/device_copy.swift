import Metal

let size = 2 * 1024 * 1024 * 1024
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let source = gpu.makeBuffer(length: size, options: .storageModePrivate)!
let destination = gpu.makeBuffer(length: size, options: .storageModePrivate)!

let initCommand = queue.makeCommandBuffer()!
let initBlit = initCommand.makeBlitCommandEncoder()!
initBlit.fill(buffer: source, range: 0..<size, value: 17)
initBlit.endEncoding()
initCommand.commit()
initCommand.waitUntilCompleted()
precondition(initCommand.status == .completed)

for i in 0..<10 {
    let command = queue.makeCommandBuffer()!
    let blit = command.makeBlitCommandEncoder()!
    blit.copy(from: source, sourceOffset: 0, to: destination, destinationOffset: 0, size: size)
    blit.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    precondition(command.status == .completed)
    if i > 0 {
        print(Double(2 * size) / (command.gpuEndTime - command.gpuStartTime) / 1e9)
    }
}
