// anemll-server: an OpenAI-style HTTP front for AnemllCore, so Lemonade (the Off Grid one API) can start an
// ANEMLL model on the Apple Neural Engine like any other engine.
//
// Why it exists: ANEMLL ships a CLI and a library but no server, and the one community server
// (alexgusevski/anemll-server) carries no licence and needs Python, which an iPhone cannot run.
// This adapter only translates requests: the model work is all AnemllCore's.
//
//   anemll-server --meta <dir>/meta.yaml [--host 127.0.0.1] [--port 8080] [--name <model id>]
//
// GET /health, GET /v1/models, GET /ran_on, POST /v1/chat/completions (stream or not). One request runs at a time.

import AnemllCore
import Foundation
import Network

struct Options {
    var meta = ""
    var host = "127.0.0.1"
    var port: UInt16 = 8080
    var name = "anemll"

    static func parse(_ args: [String]) -> Options {
        var o = Options()
        var i = 1
        while i < args.count {
            let value = i + 1 < args.count ? args[i + 1] : ""
            switch args[i] {
            case "--meta": o.meta = value; i += 1
            case "--host": o.host = value; i += 1
            case "--port": o.port = UInt16(value) ?? o.port; i += 1
            case "--name": o.name = value; i += 1
            default: break
            }
            i += 1
        }
        return o
    }
}

// The loaded model. Generation is not re-entrant, so requests queue on this actor.
actor Engine {
    let tokenizer: Tokenizer
    let inference: InferenceManager
    let contextLength: Int
    let thinkingTemplate: Bool

    init(meta: String) async throws {
        let config = try YAMLConfig.load(from: meta)
        let prefix = config.modelPrefix.lowercased()
        let template = prefix.contains("gemma") ? "gemma3"
            : prefix.contains("llama") ? "llama"
            : prefix.contains("qwen") ? "qwen"
            : (prefix.contains("hermes") ? "deephermes" : "default")
        tokenizer = try await Tokenizer(modelPath: config.tokenizerModel, template: template, debugLevel: 0)
        let models = try await ModelLoader(progressDelegate: nil).loadModel(from: config)
        inference = try InferenceManager(
            models: models,
            contextLength: config.contextLength,
            batchSize: config.batchSize,
            splitLMHead: config.splitLMHead,
            debugLevel: 0,
            v110: config.configVersion == "0.1.1",
            argmaxInModel: config.argmaxInModel,
            slidingWindow: config.slidingWindow,
            updateMaskPrefill: config.updateMaskPrefill,
            prefillDynamicSlice: config.prefillDynamicSlice,
            modelPrefix: config.modelPrefix,
            vocabSize: config.vocabSize,
            lmHeadChunkSizes: config.lmHeadChunkSizes
        )
        contextLength = config.contextLength
        thinkingTemplate = prefix.contains("qwen")
    }

    // Runs one chat; onText gets each new piece of text as it is decoded.
    func chat(_ messages: [Tokenizer.ChatMessage], maxTokens: Int, temperature: Float, templateContext: [String: Any]? = nil,
              onText: @escaping @Sendable (String) -> Void) async throws -> (text: String, prompt: Int, completion: Int, stop: String) {
        var tokens = tokenizer.applyChatTemplate(input: messages, addGenerationPrompt: true)
        // swift-transformers cannot pass template variables (it throws "Not implemented"), so enable_thinking=false is
        // written here as the Qwen3 template writes it: an empty think block after the assistant turn opens.
        if templateContext?["enable_thinking"] as? Bool == false, thinkingTemplate {
            tokens += tokenizer.tokenize("<think>\n\n</think>\n\n")
        }
        let budget = max(1, min(maxTokens, contextLength - tokens.count))
        var seen: [Int] = []
        var sent = ""
        let tok = tokenizer
        let (generated, _, stop) = try await inference.generateResponse(
            initialTokens: tokens, temperature: temperature, maxTokens: budget,
            eosTokens: tokenizer.eosTokenIds, tokenizer: tokenizer,
            onToken: { token in
                // Decode the whole reply each time and send only what is new, so multi-token characters stay whole.
                seen.append(token)
                let text = tok.decode(tokens: seen)
                if text.hasPrefix(sent), text.count > sent.count, !text.hasSuffix("\u{FFFD}") {
                    onText(String(text.dropFirst(sent.count)))
                    sent = text
                }
            })
        return (tokenizer.decode(tokens: generated), tokens.count, generated.count, stop == "max_tokens" ? "length" : "stop")
    }
}

// Splits "<think>…</think>answer" the way llama-server and mlx_lm.server report it.
func splitThinking(_ text: String) -> (reasoning: String?, content: String) {
    guard let end = text.range(of: "</think>") else { return (nil, text) }
    var reasoning = String(text[..<end.lowerBound])
    if let start = reasoning.range(of: "<think>") { reasoning = String(reasoning[start.upperBound...]) }
    return (reasoning, String(text[end.upperBound...]))
}

func json(_ object: Any) -> Data { (try? JSONSerialization.data(withJSONObject: object)) ?? Data("{}".utf8) }

final class Server: @unchecked Sendable {
    let options: Options
    var engine: Engine?
    var loadError: String?
    var tokensRun = 0  // tokens through the model so far, for /ran_on
    let queue = DispatchQueue(label: "anemll-server")

    init(options: Options) { self.options = options }

    func start() throws {
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: NWEndpoint.Host(options.host),
                                                          port: NWEndpoint.Port(rawValue: options.port)!)
        let listener = try NWListener(using: params)
        listener.newConnectionHandler = { [weak self] connection in
            connection.start(queue: self?.queue ?? .main)
            self?.read(connection, buffer: Data())
        }
        listener.stateUpdateHandler = { state in
            if case .failed(let error) = state {
                FileHandle.standardError.write(Data("listen failed: \(error)\n".utf8))
                exit(1)
            }
        }
        listener.start(queue: queue)
        print("anemll-server listening on \(options.host):\(options.port)")
    }

    // Reads one HTTP request (headers, then Content-Length bytes of body).
    func read(_ connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, done, error in
            guard let self else { return }
            var buffer = buffer
            if let data { buffer.append(data) }
            if let headerEnd = buffer.range(of: Data("\r\n\r\n".utf8)) {
                let head = String(decoding: buffer[..<headerEnd.lowerBound], as: UTF8.self)
                let lines = head.components(separatedBy: "\r\n")
                let parts = (lines.first ?? "").split(separator: " ")
                let length = lines.dropFirst().compactMap { line -> Int? in
                    let kv = line.split(separator: ":", maxSplits: 1)
                    return kv.count == 2 && kv[0].lowercased() == "content-length"
                        ? Int(kv[1].trimmingCharacters(in: .whitespaces)) : nil
                }.first ?? 0
                let body = buffer[headerEnd.upperBound...]
                if body.count >= length, parts.count >= 2 {
                    self.handle(connection, method: String(parts[0]), path: String(parts[1]), body: Data(body.prefix(length)))
                    return
                }
            }
            if done || error != nil { connection.cancel(); return }
            self.read(connection, buffer: buffer)
        }
    }

    func send(_ connection: NWConnection, status: Int, body: Data, type: String = "application/json") {
        let reason = [200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error", 503: "Service Unavailable"][status] ?? "OK"
        var out = Data("HTTP/1.1 \(status) \(reason)\r\nContent-Type: \(type)\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n".utf8)
        out.append(body)
        connection.send(content: out, completion: .contentProcessed { _ in connection.cancel() })
    }

    func handle(_ connection: NWConnection, method: String, path: String, body: Data) {
        let route = path.split(separator: "?").first.map(String.init) ?? path
        switch (method, route) {
        case ("GET", "/health"):
            if let loadError { send(connection, status: 500, body: json(["status": "error", "error": loadError])) }
            else { send(connection, status: engine == nil ? 503 : 200, body: json(["status": engine == nil ? "loading" : "ok"])) }
        case ("GET", "/v1/models"), ("GET", "/models"):
            send(connection, status: 200, body: json(["object": "list", "data": [["id": options.name, "object": "model", "owned_by": "anemll"]]]))
        case ("GET", "/ran_on"):
            // AnemllCore loads every part with .cpuAndNeuralEngine; Core ML places the work on the Neural Engine.
            send(connection, status: 200, body: json(["ANE": ["ops": tokensRun, "type": "npu",
                                                             "description": "Apple Neural Engine (Core ML, ANEMLL)"]]))
        case ("POST", "/v1/chat/completions"), ("POST", "/chat/completions"):
            chat(connection, body: body)
        default:
            send(connection, status: 404, body: json(["error": ["message": "no route \(method) \(route)"]]))
        }
    }

    func chat(_ connection: NWConnection, body: Data) {
        guard let engine else {
            send(connection, status: 503, body: json(["error": ["message": loadError ?? "model is still loading"]]))
            return
        }
        guard let request = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let raw = request["messages"] as? [[String: Any]] else {
            send(connection, status: 400, body: json(["error": ["message": "messages is required"]]))
            return
        }
        let messages: [Tokenizer.ChatMessage] = raw.map { m in
            let content: String
            if let text = m["content"] as? String { content = text }
            else if let parts = m["content"] as? [[String: Any]] {
                content = parts.compactMap { $0["type"] as? String == "text" ? $0["text"] as? String : nil }.joined(separator: "\n")
            } else { content = "" }
            switch m["role"] as? String {
            case "system": return .system(content)
            case "assistant": return .assistant(content)
            default: return .user(content)
            }
        }
        // chat_template_kwargs go to the model's own template, as Hugging Face and llama.cpp pass them
        // (Qwen3's enable_thinking=false writes an empty <think></think> block, not a /no_think in the text).
        let templateContext = request["chat_template_kwargs"] as? [String: Any]
        let maxTokens = (request["max_completion_tokens"] as? Int) ?? (request["max_tokens"] as? Int) ?? 512
        let temperature = Float((request["temperature"] as? Double) ?? 0.0)
        let stream = request["stream"] as? Bool ?? false
        let id = "chatcmpl-\(UUID().uuidString.prefix(12))"
        let created = Int(Date().timeIntervalSince1970)
        let model = options.name

        if stream {
            connection.send(content: Data("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".utf8),
                            completion: .contentProcessed { _ in })
        }
        let event: @Sendable ([String: Any]) -> Void = { payload in
            var chunk = Data("data: ".utf8); chunk.append(json(payload)); chunk.append(Data("\n\n".utf8))
            connection.send(content: chunk, completion: .contentProcessed { _ in })
        }
        Task {
            do {
                let result = try await engine.chat(messages, maxTokens: maxTokens, temperature: temperature, templateContext: templateContext) { piece in
                    guard stream else { return }
                    event(["id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [["index": 0, "delta": ["content": piece], "finish_reason": NSNull()]]])
                }
                self.queue.async { self.tokensRun += result.prompt + result.completion }
                let usage = ["prompt_tokens": result.prompt, "completion_tokens": result.completion,
                             "total_tokens": result.prompt + result.completion]
                if stream {
                    event(["id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [["index": 0, "delta": [String: Any](), "finish_reason": result.stop]], "usage": usage])
                    connection.send(content: Data("data: [DONE]\n\n".utf8), completion: .contentProcessed { _ in connection.cancel() })
                } else {
                    let (reasoning, content) = splitThinking(result.text)
                    var message: [String: Any] = ["role": "assistant", "content": content.trimmingCharacters(in: .whitespacesAndNewlines)]
                    if let reasoning { message["reasoning_content"] = reasoning.trimmingCharacters(in: .whitespacesAndNewlines) }
                    self.send(connection, status: 200, body: json([
                        "id": id, "object": "chat.completion", "created": created, "model": model,
                        "choices": [["index": 0, "message": message, "finish_reason": result.stop]], "usage": usage]))
                }
            } catch {
                if stream { connection.cancel() }
                else { self.send(connection, status: 500, body: json(["error": ["message": "\(error)"]])) }
            }
        }
    }
}

setvbuf(stdout, nil, _IOLBF, 0)
let options = Options.parse(CommandLine.arguments)
guard !options.meta.isEmpty else {
    FileHandle.standardError.write(Data("usage: anemll-server --meta <model dir>/meta.yaml [--host H] [--port N] [--name ID]\n".utf8))
    exit(2)
}
let server = Server(options: options)
do { try server.start() } catch {
    FileHandle.standardError.write(Data("could not listen: \(error)\n".utf8))
    exit(1)
}
// Answer /health with "loading" while the model loads; a model that cannot load is an error, never a quiet fallback.
Task {
    do {
        let engine = try await Engine(meta: options.meta)
        server.queue.async { server.engine = engine }
        print("model ready: \(options.name)")
    } catch {
        server.queue.async { server.loadError = "\(error)" }
        FileHandle.standardError.write(Data("model failed to load: \(error)\n".utf8))
    }
}
dispatchMain()
