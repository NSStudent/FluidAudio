import Foundation
import XCTest

@testable import FluidAudio

final class HuggingFaceFileTransferTests: XCTestCase {
    private enum TestError: Error {
        case xetFailed
        case unexpectedLegacyDownload
        case destinationPublishedTooEarly
    }

    func testXetMetadataSelectsXetAndPublishesAtomically() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let destination = directory.appendingPathComponent("weights.bin")
        let contents = Data("xet-data".utf8)
        let file = HuggingFaceRemoteFile(
            path: "Encoder.mlmodelc/weights/weight.bin",
            size: contents.count,
            xetHash: "xet-file-id"
        )
        let staging = directory.appendingPathComponent("staging.download")
        let transfer = HuggingFaceFileTransfer(
            xetDownload: { fileID, stagingURL in
                guard fileID == "xet-file-id" else { throw TestError.xetFailed }
                guard !FileManager.default.fileExists(atPath: destination.path) else {
                    throw TestError.destinationPublishedTooEarly
                }
                try contents.write(to: stagingURL)
            },
            legacyDownload: {
                throw TestError.unexpectedLegacyDownload
            },
            temporaryURL: { _ in staging }
        )

        let method = try await transfer.transfer(file: file, to: destination)

        XCTAssertEqual(method, .xet)
        XCTAssertEqual(try Data(contentsOf: destination), contents)
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.path))
    }

    func testMissingXetMetadataUsesURLSessionPath() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let destination = directory.appendingPathComponent("metadata.json")
        let contents = Data("{}".utf8)
        let legacyTemporary = directory.appendingPathComponent("legacy.tmp")
        let file = HuggingFaceRemoteFile(path: "metadata.json", size: contents.count, xetHash: nil)
        let transfer = HuggingFaceFileTransfer(
            xetDownload: { _, _ in throw TestError.xetFailed },
            legacyDownload: {
                try contents.write(to: legacyTemporary)
                return legacyTemporary
            }
        )

        let method = try await transfer.transfer(file: file, to: destination)

        XCTAssertEqual(method, .urlSession)
        XCTAssertEqual(try Data(contentsOf: destination), contents)
    }

    func testXetFailureFallsBackToURLSession() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let destination = directory.appendingPathComponent("weights.bin")
        let staging = directory.appendingPathComponent("staging.download")
        let legacyTemporary = directory.appendingPathComponent("legacy.tmp")
        let contents = Data("fallback".utf8)
        let file = HuggingFaceRemoteFile(
            path: "weights.bin",
            size: contents.count,
            xetHash: "xet-file-id"
        )
        let transfer = HuggingFaceFileTransfer(
            xetDownload: { _, stagingURL in
                try Data("partial".utf8).write(to: stagingURL)
                throw TestError.xetFailed
            },
            legacyDownload: {
                try contents.write(to: legacyTemporary)
                return legacyTemporary
            },
            temporaryURL: { _ in staging }
        )

        let method = try await transfer.transfer(file: file, to: destination)

        XCTAssertEqual(method, .urlSessionFallback)
        XCTAssertEqual(try Data(contentsOf: destination), contents)
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacyTemporary.path))
    }

    func testCancellationDoesNotFallbackOrPublishPartialFile() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let destination = directory.appendingPathComponent("weights.bin")
        let staging = directory.appendingPathComponent("staging.download")
        let file = HuggingFaceRemoteFile(
            path: "weights.bin",
            size: 7,
            xetHash: "xet-file-id"
        )
        let transfer = HuggingFaceFileTransfer(
            xetDownload: { _, stagingURL in
                try Data("partial".utf8).write(to: stagingURL)
                throw CancellationError()
            },
            legacyDownload: {
                throw TestError.unexpectedLegacyDownload
            },
            temporaryURL: { _ in staging }
        )

        do {
            _ = try await transfer.transfer(file: file, to: destination)
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
            XCTAssertFalse(FileManager.default.fileExists(atPath: staging.path))
        }
    }

    func testSizeMismatchDoesNotPublishFinalFile() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let destination = directory.appendingPathComponent("weights.bin")
        let file = HuggingFaceRemoteFile(path: "weights.bin", size: 99, xetHash: nil)
        let transfer = HuggingFaceFileTransfer(
            xetDownload: nil,
            legacyDownload: {
                let temporary = directory.appendingPathComponent("legacy.tmp")
                try Data("short".utf8).write(to: temporary)
                return temporary
            }
        )

        do {
            _ = try await transfer.transfer(file: file, to: destination)
            XCTFail("Expected size mismatch")
        } catch is HuggingFaceFileTransferError {
            XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
        }
    }

    func testRealPublicXetDownloadWhenOptedIn() async throws {
        guard ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_XET_NETWORK_TESTS"] == "1" else {
            throw XCTSkip("Set FLUIDAUDIO_RUN_XET_NETWORK_TESTS=1 to run the public Xet smoke test")
        }

        let repository = "FluidInference/parakeet-tdt-0.6b-v3-coreml"
        let remotePath = "Encoder.mlmodelc/coremldata.bin"
        let expectedSize = 485
        let encodedPath =
            remotePath.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? remotePath
        let resolveURL = try ModelRegistry.resolveModel(repository, encodedPath)
        guard
            let xetHash = try await DownloadUtils.discoverXetHash(
                using: URLRequest(url: resolveURL)
            )
        else {
            XCTFail("Expected the public resolve response to advertise an X-Xet-Hash")
            return
        }

        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let destination = directory.appendingPathComponent("coremldata.bin")
        let session = HuggingFaceXetSession(
            refreshURL: try ModelRegistry.xetReadToken(repository),
            hubToken: nil
        )
        defer { Task { await session.shutdown() } }

        let transfer = HuggingFaceFileTransfer(
            xetDownload: { fileID, stagingURL in
                try await session.download(fileID: fileID, to: stagingURL)
            },
            legacyDownload: {
                throw TestError.unexpectedLegacyDownload
            }
        )
        let file = HuggingFaceRemoteFile(path: remotePath, size: expectedSize, xetHash: xetHash)

        let method = try await transfer.transfer(file: file, to: destination)

        XCTAssertEqual(method, .xet)
        XCTAssertEqual(try Data(contentsOf: destination).count, expectedSize)
        await session.shutdown()
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }
}
