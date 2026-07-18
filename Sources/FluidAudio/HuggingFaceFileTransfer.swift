import Foundation
import Xet

final class HuggingFaceRedirectBlocker: NSObject, URLSessionTaskDelegate, Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

struct HuggingFaceRemoteFile: Equatable, Sendable {
    let path: String
    let size: Int
    let xetHash: String?
}

enum HuggingFaceTransferMethod: Equatable, Sendable {
    case xet
    case urlSession
    case urlSessionFallback
}

enum HuggingFaceFileTransferError: LocalizedError {
    case sizeMismatch(path: String, expected: Int, actual: Int)

    var errorDescription: String? {
        switch self {
        case .sizeMismatch(let path, let expected, let actual):
            return "Downloaded file size mismatch for \(path): expected \(expected), got \(actual)"
        }
    }
}

/// A repository-scoped Xet downloader with deliberately bounded resource usage.
struct HuggingFaceXetSession: Sendable {
    private let downloader: XetDownloader

    init(refreshURL: URL, hubToken: String?) {
        var configuration = XetDownloader.Configuration.default
        configuration.maxConcurrentFetches = 16
        configuration.maxConcurrentDecodes = min(
            4,
            max(1, ProcessInfo.processInfo.activeProcessorCount)
        )
        configuration.maxInflightBuffers = 4
        configuration.connectionsPerHost = 8
        configuration.prewarmedConnections = 4
        configuration.poolSize = 2
        configuration.connectTimeout = 60
        configuration.readTimeout = 300
        configuration.enableMultipath = false

        downloader = XetDownloader(
            refreshURL: refreshURL,
            hubToken: hubToken,
            configuration: configuration
        )
    }

    func download(fileID: String, to destination: URL) async throws {
        try Task.checkCancellation()
        _ = try await downloader.download(fileID, to: destination)
        try Task.checkCancellation()
    }

    func shutdown() async {
        try? await downloader.shutdown()
    }
}

/// Selects Xet when metadata supports it, preserves URLSession as a fallback,
/// and publishes the destination only after a complete, validated transfer.
struct HuggingFaceFileTransfer: Sendable {
    typealias XetDownload = @Sendable (_ fileID: String, _ destination: URL) async throws -> Void
    typealias LegacyDownload = @Sendable () async throws -> URL
    typealias TemporaryURL = @Sendable (_ destination: URL) -> URL

    let xetDownload: XetDownload?
    let legacyDownload: LegacyDownload
    let temporaryURL: TemporaryURL

    init(
        xetDownload: XetDownload?,
        legacyDownload: @escaping LegacyDownload,
        temporaryURL: @escaping TemporaryURL = Self.uniqueSiblingURL
    ) {
        self.xetDownload = xetDownload
        self.legacyDownload = legacyDownload
        self.temporaryURL = temporaryURL
    }

    func transfer(
        file: HuggingFaceRemoteFile,
        to destination: URL
    ) async throws -> HuggingFaceTransferMethod {
        try Task.checkCancellation()

        let fileManager = FileManager.default
        let parent = destination.deletingLastPathComponent()
        try fileManager.createDirectory(at: parent, withIntermediateDirectories: true)

        let stagingURL = temporaryURL(destination)
        try? fileManager.removeItem(at: stagingURL)
        var legacyTemporaryURL: URL?

        defer {
            try? fileManager.removeItem(at: stagingURL)
            if let legacyTemporaryURL {
                try? fileManager.removeItem(at: legacyTemporaryURL)
            }
        }

        if let xetHash = file.xetHash, let xetDownload {
            do {
                try await xetDownload(xetHash, stagingURL)
                try Task.checkCancellation()
                try validate(file: file, at: stagingURL)
                try Task.checkCancellation()
                try publish(stagingURL, to: destination)
                return .xet
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                try? fileManager.removeItem(at: stagingURL)
                try Task.checkCancellation()

                let downloadedURL = try await legacyDownload()
                legacyTemporaryURL = downloadedURL
                try Task.checkCancellation()
                try stageLegacyDownload(downloadedURL, at: stagingURL)
                legacyTemporaryURL = nil
                try validate(file: file, at: stagingURL)
                try Task.checkCancellation()
                try publish(stagingURL, to: destination)
                return .urlSessionFallback
            }
        }

        let downloadedURL = try await legacyDownload()
        legacyTemporaryURL = downloadedURL
        try Task.checkCancellation()
        try stageLegacyDownload(downloadedURL, at: stagingURL)
        legacyTemporaryURL = nil
        try validate(file: file, at: stagingURL)
        try Task.checkCancellation()
        try publish(stagingURL, to: destination)
        return .urlSession
    }

    private func stageLegacyDownload(_ source: URL, at stagingURL: URL) throws {
        let fileManager = FileManager.default
        try? fileManager.removeItem(at: stagingURL)
        try fileManager.moveItem(at: source, to: stagingURL)
    }

    private func validate(file: HuggingFaceRemoteFile, at url: URL) throws {
        guard file.size >= 0 else { return }
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        let actualSize = (attributes[.size] as? NSNumber)?.intValue ?? -1
        guard actualSize == file.size else {
            throw HuggingFaceFileTransferError.sizeMismatch(
                path: file.path,
                expected: file.size,
                actual: actualSize
            )
        }
    }

    private func publish(_ stagingURL: URL, to destination: URL) throws {
        let fileManager = FileManager.default
        if fileManager.fileExists(atPath: destination.path) {
            try fileManager.removeItem(at: destination)
        }
        try fileManager.moveItem(at: stagingURL, to: destination)
    }

    private static func uniqueSiblingURL(for destination: URL) -> URL {
        destination.deletingLastPathComponent().appendingPathComponent(
            ".\(destination.lastPathComponent).\(UUID().uuidString).download",
            isDirectory: false
        )
    }
}
