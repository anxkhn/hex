import AVFAudio
import Foundation
import Speech

private struct BridgeSegment: Codable {
    let startMs: Int64
    let endMs: Int64
    let text: String
}

private struct BridgeTranscript: Codable {
    let text: String
    let segments: [BridgeSegment]
}

private struct BridgePartial: Codable {
    let stable: String
    let tentative: String
}

private let sourceSampleRate: Double = 16_000
private let maxPendingStreamSamples = 16_000 * 10

private let sourceAudioFormat = AVAudioFormat(
    commonFormat: .pcmFormatFloat32,
    sampleRate: sourceSampleRate,
    channels: 1,
    interleaved: false
)!

private func makeSourcePCMBuffer(samples: [Float]) throws -> AVAudioPCMBuffer {
    guard !samples.isEmpty,
          let buffer = AVAudioPCMBuffer(
              pcmFormat: sourceAudioFormat,
              frameCapacity: AVAudioFrameCount(samples.count)
          ),
          let channel = buffer.floatChannelData?[0] else {
        throw BridgeError("Could not allocate an Apple Speech audio buffer.")
    }
    buffer.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer { source in
        channel.update(from: source.baseAddress!, count: samples.count)
    }
    return buffer
}

private func parseVocabulary(_ raw: UnsafePointer<CChar>?) -> [String] {
    guard let raw else { return [] }
    let data = Data(String(cString: raw).utf8)
    guard let decoded = try? JSONDecoder().decode([String].self, from: data) else {
        return []
    }
    return decoded
}

@available(macOS 26.0, *)
private func makeAnalysisContext(_ vocabulary: [String]) -> AnalysisContext {
    let context = AnalysisContext()
    if !vocabulary.isEmpty {
        context.contextualStrings[.general] = vocabulary
    }
    return context
}

@available(macOS 26.0, *)
private final class AppleSpeechAudioConverter: @unchecked Sendable {
    private let targetFormat: AVAudioFormat
    private var converter: AVAudioConverter?

    init(targetFormat: AVAudioFormat) {
        self.targetFormat = targetFormat
    }

    func convert(samples: [Float]) throws -> [AnalyzerInput] {
        let sourceBuffer = try makeSourcePCMBuffer(samples: samples)
        if sourceBuffer.format == targetFormat {
            return [AnalyzerInput(buffer: sourceBuffer)]
        }
        if converter == nil {
            converter = AVAudioConverter(from: sourceBuffer.format, to: targetFormat)
        }
        guard let converter else {
            throw BridgeError("Could not create an Apple Speech audio converter.")
        }

        let capacity = AVAudioFrameCount(
            ceil(Double(sourceBuffer.frameLength) * targetFormat.sampleRate / sourceBuffer.format.sampleRate)
        ) + 64
        guard let outputBuffer = AVAudioPCMBuffer(
            pcmFormat: targetFormat,
            frameCapacity: capacity
        ) else {
            throw BridgeError("Could not allocate a converted Apple Speech audio buffer.")
        }

        var supplied = false
        var conversionError: NSError?
        let status = converter.convert(to: outputBuffer, error: &conversionError) { _, inputStatus in
            if supplied {
                inputStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            inputStatus.pointee = .haveData
            return sourceBuffer
        }
        guard status != .error, conversionError == nil else {
            throw conversionError ?? BridgeError("Apple Speech audio conversion failed.")
        }
        guard outputBuffer.frameLength > 0 else { return [] }
        return [AnalyzerInput(buffer: outputBuffer)]
    }

    func flush() throws -> [AnalyzerInput] {
        guard let converter else { return [] }
        var inputs: [AnalyzerInput] = []
        while true {
            guard let outputBuffer = AVAudioPCMBuffer(
                pcmFormat: targetFormat,
                frameCapacity: 1024
            ) else {
                throw BridgeError("Could not allocate a flush buffer for Apple Speech.")
            }
            var conversionError: NSError?
            let status = converter.convert(to: outputBuffer, error: &conversionError) { _, inputStatus in
                inputStatus.pointee = .endOfStream
                return nil
            }
            if let conversionError {
                throw conversionError
            }
            if outputBuffer.frameLength > 0 {
                inputs.append(AnalyzerInput(buffer: outputBuffer))
            }
            if status == .endOfStream || outputBuffer.frameLength == 0 {
                break
            }
        }
        return inputs
    }
}

@available(macOS 26.0, *)
private actor AppleSpeechAssetReservations {
    static let shared = AppleSpeechAssetReservations()

    private enum State {
        case acquiring(Int, Task<Void, Error>, Int)
        case reserved(Int)
        case releasing(Int, Task<Void, Never>)
    }

    private var generation = 0
    private var states: [String: State] = [:]

    func acquire(_ locale: Locale) async throws {
        let key = locale.identifier(.bcp47)
        while true {
            switch states[key] {
            case nil:
                generation += 1
                let currentGeneration = generation
                let acquisition = Task {
                    _ = try await AssetInventory.reserve(locale: locale)
                }
                states[key] = .acquiring(currentGeneration, acquisition, 1)
                try await finishAcquisition(acquisition, generation: currentGeneration, key: key)
                return
            case .reserved(let references):
                states[key] = .reserved(references + 1)
                return
            case .acquiring(let currentGeneration, let acquisition, let references):
                states[key] = .acquiring(currentGeneration, acquisition, references + 1)
                try await finishAcquisition(acquisition, generation: currentGeneration, key: key)
                return
            case .releasing(let currentGeneration, let release):
                await release.value
                if case .releasing(let generation, _) = states[key],
                   generation == currentGeneration {
                    states[key] = nil
                }
            }
        }
    }

    private func finishAcquisition(
        _ acquisition: Task<Void, Error>,
        generation currentGeneration: Int,
        key: String
    ) async throws {
        do {
            try await acquisition.value
            if case .acquiring(let generation, _, let references) = states[key],
               generation == currentGeneration {
                states[key] = .reserved(references)
            }
        } catch {
            if case .acquiring(let generation, _, _) = states[key],
               generation == currentGeneration {
                states[key] = nil
            }
            throw error
        }
    }

    func release(_ locale: Locale) async {
        let key = locale.identifier(.bcp47)
        guard case .reserved(let references) = states[key] else { return }
        if references > 1 {
            states[key] = .reserved(references - 1)
        } else {
            generation += 1
            let currentGeneration = generation
            let release = Task {
                _ = await AssetInventory.release(reservedLocale: locale)
            }
            states[key] = .releasing(currentGeneration, release)
            await release.value
            if case .releasing(let generation, _) = states[key],
               generation == currentGeneration {
                states[key] = nil
                if states.isEmpty {
                    await SpeechModels.endRetention()
                }
            }
        }
    }
}

@available(macOS 26.0, *)
private func resolveSupportedLocale(_ requested: Locale) async -> Locale? {
    if requested.region == nil,
       let langCode = requested.language.languageCode,
       let currentRegion = Locale.current.region {
        let regional = Locale(
            components: Locale.Components(languageCode: langCode, languageRegion: currentRegion)
        )
        if let supported = await SpeechTranscriber.supportedLocale(equivalentTo: regional) {
            return supported
        }
    }
    return await SpeechTranscriber.supportedLocale(equivalentTo: requested)
}

@available(macOS 26.0, *)
private actor AppleSpeechSession {
    let locale: Locale
    private var prepared: (SpeechTranscriber, SpeechAnalyzer, AVAudioFormat)?
    private var cachedFormat: AVAudioFormat?
    private var localeReserved = false
    private var releaseWhenIdle = false
    private var transcriptionActive = false

    init(locale: Locale) {
        self.locale = locale
    }

    func prepare() async throws {
        try await AppleSpeechAssetReservations.shared.acquire(locale)
        localeReserved = true

        do {
            let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
            let status = await AssetInventory.status(forModules: [transcriber])
            if status != .installed,
               let request = try await AssetInventory.assetInstallationRequest(
                   supporting: [transcriber]
               ) {
                try await request.downloadAndInstall()
            }
            guard await AssetInventory.status(forModules: [transcriber]) == .installed else {
                throw BridgeError("Apple Speech assets are not installed for \(locale.identifier).")
            }
            let format = await SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: [transcriber]
            ) ?? sourceAudioFormat
            cachedFormat = format
            let analyzer = makeAnalyzer(transcriber)
            try await analyzer.prepareToAnalyze(in: format)
            prepared = (transcriber, analyzer, format)
        } catch {
            await releaseAssets()
            throw error
        }
    }

    func preferredFormat() -> AVAudioFormat? {
        cachedFormat
    }

    func transcribe(samples: [Float], vocabulary: [String]) async throws -> BridgeTranscript {
        guard !transcriptionActive else {
            throw BridgeError("Apple Speech is still canceling the previous transcription.")
        }
        transcriptionActive = true
        do {
            let transcript = try await performTranscription(samples: samples, vocabulary: vocabulary)
            await finishTranscription()
            return transcript
        } catch {
            await finishTranscription()
            throw error
        }
    }

    func releaseAssets() async {
        prepared = nil
        if transcriptionActive {
            releaseWhenIdle = true
            return
        }
        await releaseReservedLocale()
    }

    deinit {
        guard localeReserved else { return }
        let locale = locale
        Task {
            await AppleSpeechAssetReservations.shared.release(locale)
        }
    }

    private func performTranscription(
        samples: [Float],
        vocabulary: [String]
    ) async throws -> BridgeTranscript {
        let transcriber: SpeechTranscriber
        let analyzer: SpeechAnalyzer
        let targetFormat: AVAudioFormat
        if let prepared {
            (transcriber, analyzer, targetFormat) = prepared
            self.prepared = nil
        } else {
            transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
            targetFormat = await SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: [transcriber]
            ) ?? sourceAudioFormat
            analyzer = makeAnalyzer(transcriber)
        }
        if !vocabulary.isEmpty {
            try await analyzer.setContext(makeAnalysisContext(vocabulary))
        }

        let converter = AppleSpeechAudioConverter(targetFormat: targetFormat)
        var inputs = try converter.convert(samples: samples)
        inputs.append(contentsOf: try converter.flush())

        let input = AsyncStream<AnalyzerInput> { continuation in
            for item in inputs {
                continuation.yield(item)
            }
            continuation.finish()
        }
        let results = Task {
            try await Self.collectTranscript(from: transcriber)
        }

        return try await withTaskCancellationHandler {
            do {
                if let lastSampleTime = try await analyzer.analyzeSequence(input) {
                    try await analyzer.finalizeAndFinish(through: lastSampleTime)
                } else {
                    await analyzer.cancelAndFinishNow()
                }
                return try await results.value
            } catch {
                results.cancel()
                await analyzer.cancelAndFinishNow()
                _ = try? await results.value
                throw error
            }
        } onCancel: {
            results.cancel()
            Task {
                await analyzer.cancelAndFinishNow()
            }
        }
    }

    private func finishTranscription() async {
        transcriptionActive = false
        if releaseWhenIdle {
            releaseWhenIdle = false
            await releaseReservedLocale()
        }
    }

    private func releaseReservedLocale() async {
        guard localeReserved else { return }
        localeReserved = false
        await AppleSpeechAssetReservations.shared.release(locale)
    }

    private static func collectTranscript(
        from transcriber: SpeechTranscriber
    ) async throws -> BridgeTranscript {
        var text = AttributedString()
        var segments: [BridgeSegment] = []
        for try await result in transcriber.results where result.isFinal {
            text += result.text
            let resultText = String(result.text.characters)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !resultText.isEmpty {
                let start = result.range.start.seconds
                let end = result.range.end.seconds
                segments.append(
                    BridgeSegment(
                        startMs: Int64((start * 1_000).rounded()),
                        endMs: Int64((end * 1_000).rounded()),
                        text: resultText
                    )
                )
            }
        }
        let finalText = String(text.characters)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !finalText.isEmpty else {
            throw BridgeError("Apple Speech did not detect any speech.")
        }
        return BridgeTranscript(text: finalText, segments: segments)
    }

    private func makeAnalyzer(_ transcriber: SpeechTranscriber) -> SpeechAnalyzer {
        SpeechAnalyzer(
            modules: [transcriber],
            options: SpeechAnalyzer.Options(
                priority: .userInitiated,
                modelRetention: .processLifetime
            )
        )
    }
}

@available(macOS 26.0, *)
private final class AppleSpeechLiveStream: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: AsyncStream<AnalyzerInput>.Continuation?
    private var converter: AppleSpeechAudioConverter?
    private var pending: [[Float]] = []
    private var pendingSamples = 0
    private var stable = ""
    private var tentative = ""
    private var segments: [BridgeSegment] = []
    private var isClosed = false
    private var isFinished = false
    private var streamError: Error?
    private var setupTask: Task<(SpeechAnalyzer, Task<Void, Never>), Error>?

    init(session: AppleSpeechSession, vocabulary: [String]) {
        setupTask = Task.detached { [weak self] in
            guard let self else {
                throw BridgeError("Apple Speech live stream was released before starting.")
            }
            do {
                return try await self.start(session: session, vocabulary: vocabulary)
            } catch {
                self.lock.withLock {
                    if self.streamError == nil { self.streamError = error }
                }
                throw error
            }
        }
    }

    private func start(
        session: AppleSpeechSession,
        vocabulary: [String]
    ) async throws -> (SpeechAnalyzer, Task<Void, Never>) {
        let transcriber = SpeechTranscriber(
            locale: session.locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults, .fastResults],
            attributeOptions: []
        )
        let format: AVAudioFormat
        if let cached = await session.preferredFormat() {
            format = cached
        } else {
            format = await SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: [transcriber]
            ) ?? sourceAudioFormat
        }
        try Task.checkCancellation()
        let (stream, continuation) = AsyncStream.makeStream(of: AnalyzerInput.self)
        let analyzer = SpeechAnalyzer(
            inputSequence: stream,
            modules: [transcriber],
            options: SpeechAnalyzer.Options(
                priority: .userInitiated,
                modelRetention: .processLifetime
            ),
            analysisContext: makeAnalysisContext(vocabulary)
        )

        let results = Task.detached { [weak self] in
            do {
                for try await result in transcriber.results {
                    guard let self else { return }
                    let piece = String(result.text.characters)
                    self.lock.withLock {
                        if result.isFinal {
                            self.stable += piece
                            self.tentative = ""
                            let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
                            if !trimmed.isEmpty {
                                let start = result.range.start.seconds
                                let end = result.range.end.seconds
                                self.segments.append(
                                    BridgeSegment(
                                        startMs: Int64((start * 1_000).rounded()),
                                        endMs: Int64((end * 1_000).rounded()),
                                        text: trimmed
                                    )
                                )
                            }
                        } else {
                            self.tentative = piece
                        }
                    }
                }
            } catch is CancellationError {
                // Cancellation ends the results sequence.
            } catch {
                self?.lock.withLock {
                    if self?.streamError == nil {
                        self?.streamError = error
                    }
                }
            }
        }

        let audioConverter = AppleSpeechAudioConverter(targetFormat: format)
        lock.withLock {
            self.converter = audioConverter
            if streamError != nil {
                pending.removeAll()
                pendingSamples = 0
                continuation.finish()
                return
            }
            if isClosed {
                self.drainPendingLocked(converter: audioConverter, continuation: continuation)
                self.flushAndFinishLocked(converter: audioConverter, continuation: continuation)
                return
            }
            self.continuation = continuation
            self.drainPendingLocked(converter: audioConverter, continuation: continuation)
        }

        return (analyzer, results)
    }

    func feed(samples: [Float]) throws {
        guard !samples.isEmpty else { return }
        try lock.withLock {
            if let streamError {
                throw streamError
            }
            guard !isClosed else { return }
            if let continuation, let converter {
                for input in try converter.convert(samples: samples) {
                    continuation.yield(input)
                }
            } else {
                if pendingSamples + samples.count > maxPendingStreamSamples {
                    let error = BridgeError("Apple Speech live stream startup buffer overflowed.")
                    streamError = error
                    pending.removeAll()
                    pendingSamples = 0
                    throw error
                }
                pending.append(samples)
                pendingSamples += samples.count
            }
        }
    }

    func partial() -> BridgePartial {
        lock.withLock {
            BridgePartial(stable: stable, tentative: tentative)
        }
    }

    func finalize() async throws -> BridgeTranscript {
        guard let setupTask else {
            throw BridgeError("Apple Speech live stream is already closed.")
        }
        let earlyError: Error? = lock.withLock {
            if !isClosed {
                isClosed = true
                if let continuation, let converter {
                    self.flushAndFinishLocked(converter: converter, continuation: continuation)
                    self.continuation = nil
                }
            }
            return streamError
        }
        if let earlyError {
            await cancel()
            throw earlyError
        }
        let (analyzer, results) = try await setupTask.value
        do {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
            await results.value
        } catch {
            results.cancel()
            await analyzer.cancelAndFinishNow()
            lock.withLock { isFinished = true }
            throw error
        }
        return try lock.withLock {
            isFinished = true
            if let streamError {
                throw streamError
            }
            let finalText = stable.trimmingCharacters(in: .whitespacesAndNewlines)
            return BridgeTranscript(text: finalText, segments: segments)
        }
    }

    func cancel() async {
        let task = lock.withLock { () -> Task<(SpeechAnalyzer, Task<Void, Never>), Error>? in
            if isFinished { return nil }
            isClosed = true
            isFinished = true
            pending.removeAll()
            pendingSamples = 0
            continuation?.finish()
            continuation = nil
            return setupTask
        }
        guard let task else { return }
        task.cancel()
        guard let (analyzer, results) = try? await task.value else { return }
        results.cancel()
        await analyzer.cancelAndFinishNow()
    }

    private func drainPendingLocked(
        converter: AppleSpeechAudioConverter,
        continuation: AsyncStream<AnalyzerInput>.Continuation
    ) {
        for chunk in pending {
            do {
                for input in try converter.convert(samples: chunk) {
                    continuation.yield(input)
                }
            } catch {
                if streamError == nil { streamError = error }
                break
            }
        }
        pending.removeAll()
        pendingSamples = 0
    }

    private func flushAndFinishLocked(
        converter: AppleSpeechAudioConverter,
        continuation: AsyncStream<AnalyzerInput>.Continuation
    ) {
        if streamError == nil {
            do {
                for input in try converter.flush() {
                    continuation.yield(input)
                }
            } catch {
                streamError = error
            }
        }
        continuation.finish()
    }
}

private struct BridgeError: LocalizedError {
    let message: String

    init(_ message: String) {
        self.message = message
    }

    var errorDescription: String? { message }
}

private final class BlockingResult<Value: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Result<Value, Error>?

    func store(_ value: Result<Value, Error>) {
        lock.withLock { self.value = value }
    }

    func take() -> Result<Value, Error> {
        lock.withLock { value! }
    }
}

private func blocking<Value: Sendable>(
    timeout: TimeInterval,
    operationName: String,
    _ operation: @escaping @Sendable () async throws -> Value
) -> Result<Value, Error> {
    let semaphore = DispatchSemaphore(value: 0)
    let result = BlockingResult<Value>()
    let task = Task.detached {
        do {
            result.store(.success(try await operation()))
        } catch {
            result.store(.failure(error))
        }
        semaphore.signal()
    }
    guard semaphore.wait(timeout: .now() + timeout) == .success else {
        task.cancel()
        return .failure(BridgeError("\(operationName) timed out."))
    }
    return result.take()
}

private let capabilityTimeout: TimeInterval = 5
private let preparationTimeout: TimeInterval = 15 * 60
private let transcriptionTimeout: TimeInterval = 2 * 60
private let streamFinalizeTimeout: TimeInterval = 5
private let releaseTimeout: TimeInterval = 5

private func locale(_ identifier: UnsafePointer<CChar>?) -> Locale? {
    guard let identifier else { return nil }
    return Locale(identifier: String(cString: identifier))
}

private func writeError(
    _ error: Error,
    to destination: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) {
    destination?.pointee = strdup(
        (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
    )
}

@_cdecl("hex_apple_speech_ready")
public func hexAppleSpeechReady(_ identifier: UnsafePointer<CChar>?) -> Int32 {
    guard #available(macOS 26.0, *),
          SpeechTranscriber.isAvailable,
          let requested = locale(identifier) else {
        return 0
    }
    let result = blocking(timeout: capabilityTimeout, operationName: "Apple Speech readiness check") {
        guard let supported = await resolveSupportedLocale(requested) else { return false }
        let target = supported.identifier(.bcp47)
        let installed = await SpeechTranscriber.installedLocales
        if installed.contains(where: { $0.identifier(.bcp47) == target }) {
            return true
        }
        let transcriber = SpeechTranscriber(locale: supported, preset: .transcription)
        return await AssetInventory.status(forModules: [transcriber]) == .installed
    }
    return switch result {
    case .success(let ready): ready ? 1 : 0
    case .failure: -1
    }
}

@_cdecl("hex_apple_speech_prepare")
public func hexAppleSpeechPrepare(
    _ identifier: UnsafePointer<CChar>?,
    _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 26.0, *),
          SpeechTranscriber.isAvailable,
          let requested = locale(identifier) else {
        writeError(BridgeError("Apple Speech requires macOS 26."), to: error)
        return nil
    }
    let result: Result<AppleSpeechSession, Error> = blocking(
        timeout: preparationTimeout,
        operationName: "Apple Speech preparation"
    ) {
        guard let supported = await resolveSupportedLocale(requested) else {
            throw BridgeError("Apple Speech does not support \(requested.identifier).")
        }
        let session = AppleSpeechSession(locale: supported)
        try await session.prepare()
        return session
    }
    switch result {
    case .success(let session):
        return Unmanaged.passRetained(session).toOpaque()
    case .failure(let failure):
        writeError(failure, to: error)
        return nil
    }
}

@_cdecl("hex_apple_speech_transcribe")
public func hexAppleSpeechTranscribe(
    _ opaque: UnsafeMutableRawPointer?,
    _ samples: UnsafePointer<Float>?,
    _ count: Int,
    _ vocabularyJson: UnsafePointer<CChar>?,
    _ errorOutput: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutablePointer<CChar>? {
    guard #available(macOS 26.0, *), let opaque, let samples, count > 0 else {
        writeError(BridgeError("Apple Speech received no audio."), to: errorOutput)
        return nil
    }
    let session = Unmanaged<AppleSpeechSession>.fromOpaque(opaque).takeUnretainedValue()
    let audio = Array(UnsafeBufferPointer(start: samples, count: count))
    let vocabulary = parseVocabulary(vocabularyJson)
    let result: Result<BridgeTranscript, Error> = blocking(
        timeout: transcriptionTimeout,
        operationName: "Apple Speech transcription"
    ) {
        try await session.transcribe(samples: audio, vocabulary: vocabulary)
    }
    switch result {
    case .success(let transcript):
        do {
            let data = try JSONEncoder().encode(transcript)
            return strdup(String(decoding: data, as: UTF8.self))
        } catch {
            writeError(error, to: errorOutput)
            return nil
        }
    case .failure(let failure):
        writeError(failure, to: errorOutput)
        return nil
    }
}

@_cdecl("hex_apple_speech_stream_begin")
public func hexAppleSpeechStreamBegin(
    _ opaque: UnsafeMutableRawPointer?,
    _ vocabularyJson: UnsafePointer<CChar>?,
    _ errorOutput: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 26.0, *), let opaque else {
        writeError(BridgeError("Apple Speech requires macOS 26."), to: errorOutput)
        return nil
    }
    let session = Unmanaged<AppleSpeechSession>.fromOpaque(opaque).takeUnretainedValue()
    let vocabulary = parseVocabulary(vocabularyJson)
    let stream = AppleSpeechLiveStream(session: session, vocabulary: vocabulary)
    return Unmanaged.passRetained(stream).toOpaque()
}

@_cdecl("hex_apple_speech_stream_feed")
public func hexAppleSpeechStreamFeed(
    _ opaque: UnsafeMutableRawPointer?,
    _ samples: UnsafePointer<Float>?,
    _ count: Int,
    _ errorOutput: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard #available(macOS 26.0, *), let opaque else {
        writeError(BridgeError("Apple Speech live stream is not open."), to: errorOutput)
        return -1
    }
    guard let samples, count > 0 else { return 0 }
    let stream = Unmanaged<AppleSpeechLiveStream>.fromOpaque(opaque).takeUnretainedValue()
    let audio = Array(UnsafeBufferPointer(start: samples, count: count))
    do {
        try stream.feed(samples: audio)
        return 0
    } catch {
        writeError(error, to: errorOutput)
        return -1
    }
}

@_cdecl("hex_apple_speech_stream_partial")
public func hexAppleSpeechStreamPartial(_ opaque: UnsafeMutableRawPointer?) -> UnsafeMutablePointer<CChar>? {
    guard #available(macOS 26.0, *), let opaque else { return nil }
    let stream = Unmanaged<AppleSpeechLiveStream>.fromOpaque(opaque).takeUnretainedValue()
    let partial = stream.partial()
    guard let data = try? JSONEncoder().encode(partial) else { return nil }
    return strdup(String(decoding: data, as: UTF8.self))
}

@_cdecl("hex_apple_speech_stream_finalize")
public func hexAppleSpeechStreamFinalize(
    _ opaque: UnsafeMutableRawPointer?,
    _ errorOutput: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutablePointer<CChar>? {
    guard #available(macOS 26.0, *), let opaque else {
        writeError(BridgeError("Apple Speech live stream is not open."), to: errorOutput)
        return nil
    }
    let stream = Unmanaged<AppleSpeechLiveStream>.fromOpaque(opaque).takeUnretainedValue()
    let result: Result<BridgeTranscript, Error> = blocking(
        timeout: streamFinalizeTimeout,
        operationName: "Apple Speech live stream finalization"
    ) {
        try await stream.finalize()
    }
    switch result {
    case .success(let transcript):
        do {
            let data = try JSONEncoder().encode(transcript)
            return strdup(String(decoding: data, as: UTF8.self))
        } catch {
            writeError(error, to: errorOutput)
            return nil
        }
    case .failure(let failure):
        writeError(failure, to: errorOutput)
        return nil
    }
}

@_cdecl("hex_apple_speech_stream_release")
public func hexAppleSpeechStreamRelease(_ opaque: UnsafeMutableRawPointer?) {
    guard #available(macOS 26.0, *), let opaque else { return }
    let stream = Unmanaged<AppleSpeechLiveStream>.fromOpaque(opaque).takeUnretainedValue()
    _ = blocking(timeout: releaseTimeout, operationName: "Apple Speech live stream cleanup") {
        await stream.cancel()
    }
    Unmanaged<AppleSpeechLiveStream>.fromOpaque(opaque).release()
}

@_cdecl("hex_apple_speech_release")
public func hexAppleSpeechRelease(_ opaque: UnsafeMutableRawPointer?) {
    guard #available(macOS 26.0, *), let opaque else { return }
    let session = Unmanaged<AppleSpeechSession>.fromOpaque(opaque).takeUnretainedValue()
    _ = blocking(timeout: releaseTimeout, operationName: "Apple Speech cleanup") {
        await session.releaseAssets()
    }
    Unmanaged<AppleSpeechSession>.fromOpaque(opaque).release()
}

@_cdecl("hex_apple_speech_free_string")
public func hexAppleSpeechFreeString(_ string: UnsafeMutablePointer<CChar>?) {
    free(string)
}
