// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// haven-voice-server: Bare-Metal ISO C++20 Standalone Sovereign Neural Voice Server (:11440)
// Shared OpenAI-Compatible /v1/audio/speech & /v1/audio/voices Runtime for Haven Server & Project Sanctuary

#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/g2p.hpp"
#include "haven_voice/voice_engine.hpp"

#include <atomic>
#include <cctype>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
static constexpr socket_t kInvalidSocket = INVALID_SOCKET;
static void close_socket(socket_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using socket_t = int;
static constexpr socket_t kInvalidSocket = -1;
static void close_socket(socket_t s) { close(s); }
#endif

namespace {

std::atomic<bool> g_running{true};
socket_t g_listen_sock = kInvalidSocket;

void handle_signal(int) {
    g_running.store(false);
    if (g_listen_sock != kInvalidSocket) {
        close_socket(g_listen_sock);
        g_listen_sock = kInvalidSocket;
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Clean JSON field extractors handling full UTF-8, escaped quotes, \n, \uXXXX
bool json_get_string(const std::string& body, const std::string& key, std::string& out) {
    std::string needle = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = body.find(needle, pos)) != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) p++;
        if (p >= body.size() || body[p] != ':') { pos = p; continue; }
        p++;
        while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) p++;
        if (p >= body.size() || body[p] != '"') return false;
        p++;
        std::string val;
        while (p < body.size()) {
            char c = body[p++];
            if (c == '\\' && p < body.size()) {
                char e = body[p++];
                switch (e) {
                    case '"':  val.push_back('"'); break;
                    case '\\': val.push_back('\\'); break;
                    case '/':  val.push_back('/'); break;
                    case 'b':  val.push_back('\b'); break;
                    case 'f':  val.push_back('\f'); break;
                    case 'n':  val.push_back('\n'); break;
                    case 'r':  val.push_back('\r'); break;
                    case 't':  val.push_back('\t'); break;
                    case 'u':
                        if (p + 4 <= body.size()) {
                            unsigned int cp = 0;
                            for (int k = 0; k < 4; ++k) {
                                char h = body[p + k];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                            }
                            p += 4;
                            // Handle UTF-16 surrogate pairs (e.g., emojis \uD83D\uDE0A) cleanly
                            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= body.size() && body[p] == '\\' && body[p + 1] == 'u') {
                                unsigned int lo = 0;
                                for (int k = 0; k < 4; ++k) {
                                    char h = body[p + 2 + k];
                                    lo <<= 4;
                                    if (h >= '0' && h <= '9') lo |= static_cast<unsigned int>(h - '0');
                                    else if (h >= 'a' && h <= 'f') lo |= static_cast<unsigned int>(h - 'a' + 10);
                                    else if (h >= 'A' && h <= 'F') lo |= static_cast<unsigned int>(h - 'A' + 10);
                                }
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    p += 6;
                                }
                            }
                            if (cp < 0x80) val.push_back(static_cast<char>(cp));
                            else if (cp < 0x800) {
                                val.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                val.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else if (cp < 0x10000) {
                                if (cp < 0xD800 || cp > 0xDFFF) {
                                    val.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                    val.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                    val.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                                }
                            } else if (cp <= 0x10FFFF) {
                                val.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                                val.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                                val.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                val.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                        }
                        break;
                    default: val.push_back(e); break;
                }
            } else if (c == '"') {
                out = std::move(val);
                return true;
            } else {
                val.push_back(c);
            }
        }
        return false;
    }
    return false;
}

bool json_get_float(const std::string& body, const std::string& key, float& out) {
    std::string needle = "\"" + key + "\"";
    auto pos = body.find(needle);
    if (pos == std::string::npos) return false;
    auto colon = body.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    size_t p = colon + 1;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) p++;
    size_t e = p;
    while (e < body.size() && (std::isdigit(static_cast<unsigned char>(body[e])) || body[e] == '-' || body[e] == '+' || body[e] == '.')) e++;
    if (e == p) return false;
    try {
        out = std::stof(body.substr(p, e - p));
        return true;
    } catch (...) {
        return false;
    }
}

void send_all(socket_t sock, const void* data, size_t len) {
    const char* ptr = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
        int n = static_cast<int>(send(sock, ptr + sent, static_cast<int>(std::min<size_t>(len - sent, 65536)), 0));
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

void send_response(
    socket_t sock,
    int status,
    const char* status_text,
    const char* content_type,
    const void* body,
    size_t body_len,
    const std::string& extra_headers = "") {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Cache-Control: no-store\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << "Connection: close\r\n"
        << extra_headers
        << "\r\n";
    std::string hstr = hdr.str();
    send_all(sock, hstr.data(), hstr.size());
    if (body && body_len > 0) send_all(sock, body, body_len);
}

void send_json(socket_t sock, int status, const char* status_text, const std::string& json) {
    send_response(sock, status, status_text, "application/json; charset=utf-8", json.data(), json.size());
}

std::string build_health_json(const haven_voice::VoiceEngine& engine) {
    auto t = engine.telemetry();
    auto models = engine.list_models();
    std::string runtimes;
    for (size_t i = 0; i < models.size(); ++i) {
        if (i > 0) runtimes += "+";
        runtimes += models[i].id;
    }
    if (runtimes.empty()) runtimes = "standby";

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3)
       << "{"
       << "\"ok\":" << (t.loaded ? "true" : "false") << ","
       << "\"status\":\"" << (t.loaded ? "ok" : "standby") << "\","
       << "\"engine\":\"haven-voice\","
       << "\"version\":\"" << json_escape(t.version) << "\","
       << "\"runtime\":\"" << json_escape(runtimes) << "\","
       << "\"ort_version\":\"" << json_escape(t.runtime_version) << "\","
       << "\"model_loaded\":" << (t.loaded ? "true" : "false") << ","
       << "\"backends\":{"
       << "\"phonon\":{\"loaded\":" << (t.phonon_loaded ? "true" : "false") << ",\"voices\":" << t.phonon_voices << ",\"source\":\"" << json_escape(t.phonon_source) << "\"},"
       << "\"kokoro\":{\"loaded\":" << (t.kokoro_loaded ? "true" : "false") << ",\"voices\":" << t.base_voices << ",\"presets\":" << t.custom_presets << "},"
       << "\"piper\":{\"loaded\":" << (t.piper_loaded ? "true" : "false") << ",\"voices\":" << t.piper_voices << "}"
       << "},"
       << "\"voices_count\":" << (t.base_voices + t.phonon_voices + t.piper_voices) << ","
       << "\"phonon_voices_count\":" << t.phonon_voices << ","
       << "\"kokoro_voices_count\":" << t.base_voices << ","
       << "\"piper_voices_count\":" << t.piper_voices << ","
       << "\"custom_presets_count\":" << t.custom_presets << ","
       << "\"sample_rate\":" << t.sample_rate << ","
       << "\"avx2\":" << (t.avx2 ? "true" : "false") << ","
       << "\"total_syntheses\":" << t.total_syntheses << ","
       << "\"total_audio_sec\":" << t.total_audio_sec << ","
       << "\"avg_rtf\":" << t.avg_rtf << ","
       << "\"uptime_sec\":" << t.uptime_sec
       << "}";
    return ss.str();
}

std::string build_models_json(const haven_voice::VoiceEngine& engine) {
    auto models = engine.list_models();
    std::ostringstream ss;
    ss << "{\"object\":\"list\",\"ok\":true,\"data\":[";
    for (size_t i = 0; i < models.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "{\"id\":\"" << json_escape(models[i].id) << "\","
           << "\"object\":\"model\","
           << "\"owned_by\":\"haven-voice\","
           << "\"name\":\"" << json_escape(models[i].name) << "\","
           << "\"runtime\":\"" << json_escape(models[i].runtime) << "\","
           << "\"voices_count\":" << models[i].voices_count << ","
           << "\"source\":\"" << json_escape(models[i].source_path) << "\"}";
    }
    ss << "]}";
    return ss.str();
}

std::string build_voices_json(haven_voice::VoiceEngine& engine) {
    auto all = engine.list_voices();
    auto presets = engine.list_custom_presets();

    std::ostringstream ss;
    ss << "{\"ok\":true,\"engine\":\"haven-voice\",\"count\":" << all.size() << ",\"voices\":[";
    for (size_t i = 0; i < all.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << json_escape(all[i].id) << "\"";
    }
    ss << "],\"data\":[";
    for (size_t i = 0; i < all.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "{\"id\":\"" << json_escape(all[i].id) << "\","
           << "\"name\":\"" << json_escape(all[i].name) << "\","
           << "\"engine\":\"" << json_escape(all[i].engine) << "\","
           << "\"recipe\":\"" << json_escape(all[i].recipe) << "\","
           << "\"notes\":\"" << json_escape(all[i].notes) << "\"}";
    }
    ss << "],\"presets\":[";
    for (size_t i = 0; i < presets.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "{\"name\":\"" << json_escape(presets[i].name) << "\","
           << "\"recipe\":\"" << json_escape(presets[i].recipe) << "\","
           << "\"speed\":" << presets[i].speed << ","
           << "\"notes\":\"" << json_escape(presets[i].notes) << "\"}";
    }
    ss << "]}";
    return ss.str();
}

const char* kIndexHtml = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Haven Voice C++20 — Multi-Model Sovereign Neural Speech Engine</title>
<style>
body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#090b10;color:#e5e7eb;display:flex;justify-content:center;padding:32px 16px}
.card{max-width:740px;width:100%;background:#111520;border:1px solid #242b3d;border-radius:16px;padding:24px;box-shadow:0 20px 50px rgba(0,0,0,.45)}
h1{margin:0 0 6px;font-size:20px;color:#fff;display:flex;align-items:center;gap:8px}
.badge{font-size:11px;padding:2px 8px;border-radius:999px;background:rgba(139,92,246,.18);border:1px solid rgba(139,92,246,.4);color:#c4b5fd}
.sub{color:#9ca3af;font-size:13px;margin-bottom:16px}
.row{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}
select,input,textarea{background:#0b0e16;color:#f3f4f6;border:1px solid #2a3347;border-radius:10px;padding:10px 12px;font:inherit;font-size:13.5px}
select{flex:1;min-width:170px} textarea{width:100%;box-sizing:border-box;min-height:92px;resize:vertical}
button{background:linear-gradient(135deg,#8b5cf6,#06b6d4);color:#fff;border:0;border-radius:10px;padding:10px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}
#meta{font-size:12px;color:#34d399;margin:10px 0} audio{width:100%;margin-top:8px}
</style></head><body><div class="card">
<h1>🎙️ Haven Voice C++20 <span class="badge">MULTI-MODEL</span></h1>
<div class="sub" id="status">Loading bare-metal neural voice telemetry…</div>
<div class="row">
  <select id="model" onchange="filterVoices()" title="Neural Voice Model">
    <option value="auto">Auto (Smart Route)</option>
  </select>
  <select id="voice"></select>
  <input id="speed" type="number" step="0.05" min="0.5" max="2.0" value="1.0" style="width:82px" title="Speed">
  <button id="go" onclick="speak()">▶ Synthesize 24kHz</button>
</div>
<textarea id="txt">Hey Daniel! Haven Voice C++20 is online, running Phonon and Kokoro 82M natively on bare-metal AVX2 with zero Python and zero Apple MLX.</textarea>
<div id="meta"></div>
<audio id="player" controls></audio>
</div><script>
let allVoices=[];
function filterVoices(){
  const m=document.getElementById('model').value;
  const sel=document.getElementById('voice');
  const prev=sel.value;
  const filtered=allVoices.filter(x=>{
    if(m==='auto') return true;
    if(m==='phonon') return x.engine==='phonon';
    if(m==='kokoro-82m') return x.engine==='kokoro-82m'||x.engine==='vocal-forge-preset';
    if(m==='piper') return x.engine==='piper';
    return true;
  });
  sel.innerHTML=filtered.map(x=>`<option value="${x.id}">${x.name} [${x.engine}]</option>`).join('');
  if(filtered.some(x=>x.id===prev)) sel.value=prev;
}
async function init(){
  const [h,m,v]=await Promise.all([
    fetch('/health').then(r=>r.json()),
    fetch('/v1/models').then(r=>r.json()),
    fetch('/v1/audio/voices').then(r=>r.json())
  ]);
  const parts=[];
  if(h.backends?.phonon?.loaded) parts.push(`Phonon C++20 (${h.backends.phonon.voices} voices)`);
  if(h.backends?.kokoro?.loaded) parts.push(`Kokoro-82M (${h.backends.kokoro.voices}+${h.backends.kokoro.presets})`);
  if(h.backends?.piper?.loaded) parts.push(`Piper VITS (${h.backends.piper.voices})`);
  document.getElementById('status').textContent=`${h.engine} v${h.version} · ${parts.join(' · ')} · AVX2=${h.avx2?'ON':'OFF'}`;
  const msel=document.getElementById('model');
  (m.data||[]).forEach(x=>{const o=document.createElement('option');o.value=x.id;o.textContent=`${x.name} (${x.voices_count})`;msel.appendChild(o);});
  allVoices=v.data||[];
  filterVoices();
  const harper=allVoices.find(x=>x.id==='phonon:Harper'||x.id==='phonon:ash');
  if(harper) document.getElementById('voice').value=harper.id;
}
async function speak(){
  const btn=document.getElementById('go'); btn.disabled=true;
  const t0=performance.now();
  try{
    const r=await fetch('/v1/audio/speech',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model:document.getElementById('model').value,input:document.getElementById('txt').value,voice:document.getElementById('voice').value,speed:parseFloat(document.getElementById('speed').value)||1.0,response_format:'wav'})});
    if(!r.ok) throw new Error(await r.text());
    const blob=await r.blob();
    const ms=(performance.now()-t0).toFixed(0);
    const bk=r.headers.get('X-Haven-Voice-Backend')||'?';
    const vn=r.headers.get('X-Haven-Voice-Voice')||'?';
    document.getElementById('meta').textContent=`[${bk} · ${vn}] Synthesized ${(blob.size/1024).toFixed(1)} KB WAV in ${ms} ms (RTF: ${r.headers.get('X-Haven-Voice-RTF')||'?'}x)`;
    const p=document.getElementById('player'); p.src=URL.createObjectURL(blob); p.play();
  }catch(e){document.getElementById('meta').textContent='Error: '+e.message;}
  finally{btn.disabled=false;}
}
init();
</script></body></html>)HTML";

void handle_client(socket_t client, haven_voice::VoiceEngine* engine, const std::string* api_key) {
    struct Guard {
        socket_t s;
        ~Guard() { close_socket(s); }
    } guard{client};

#ifdef _WIN32
    DWORD timeout_ms = 15000;
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
    setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
#else
    struct timeval tv{15, 0};
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_length = 0;

    while (raw.size() < 1048576) {
        int n = static_cast<int>(recv(client, buf, sizeof(buf), 0));
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs_low = to_lower_ascii(raw.substr(0, hdr_end));
                auto cl_pos = hdrs_low.find("content-length:");
                if (cl_pos != std::string::npos) {
                    size_t v = cl_pos + 15;
                    while (v < hdrs_low.size() && hdrs_low[v] == ' ') v++;
                    content_length = static_cast<size_t>(std::strtoull(hdrs_low.c_str() + v, nullptr, 10));
                    if (content_length > 1048576) {
                        send_json(client, 413, "Payload Too Large", "{\"ok\":false,\"error\":\"Request exceeds 1 MB limit.\"}");
                        return;
                    }
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_length) break;
    }

    if (hdr_end == std::string::npos) return;

    std::string req_line = raw.substr(0, raw.find("\r\n"));
    std::istringstream rl(req_line);
    std::string method, target;
    rl >> method >> target;
    auto qmark = target.find('?');
    std::string path = (qmark == std::string::npos) ? target : target.substr(0, qmark);

    if (method == "OPTIONS") {
        send_response(client, 204, "No Content", "text/plain", nullptr, 0);
        return;
    }

    // Optional Bearer API key check (skip for /health, /api/health, and /)
    if (api_key && !api_key->empty() && path != "/health" && path != "/api/health" && path != "/") {
        std::string hdrs = raw.substr(0, hdr_end);
        bool authed = false;
        size_t line_start = 0;
        while (line_start < hdrs.size()) {
            size_t line_end = hdrs.find("\r\n", line_start);
            if (line_end == std::string::npos) line_end = hdrs.size();
            std::string line = hdrs.substr(line_start, line_end - line_start);
            line_start = (line_end < hdrs.size()) ? (line_end + 2) : hdrs.size();
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            if (to_lower_ascii(line.substr(0, colon)) != "authorization") continue;
            size_t v = colon + 1;
            while (v < line.size() && (line[v] == ' ' || line[v] == '\t')) v++;
            size_t ve = line.size();
            while (ve > v && (line[ve - 1] == ' ' || line[ve - 1] == '\t' || line[ve - 1] == '\r')) ve--;
            std::string val = line.substr(v, ve - v);
            std::string expected = "Bearer " + *api_key;
            if (val.size() == expected.size()) {
                unsigned char diff = 0;
                for (size_t idx = 0; idx < val.size(); ++idx) diff |= static_cast<unsigned char>(val[idx] ^ expected[idx]);
                if (diff == 0) { authed = true; break; }
            }
        }
        if (!authed) {
            send_json(client, 401, "Unauthorized", "{\"ok\":false,\"error\":\"Invalid or missing Bearer token.\"}");
            return;
        }
    }

    std::string body = (raw.size() >= hdr_end + 4) ? raw.substr(hdr_end + 4, content_length) : "";

    if (method == "GET" && (path == "/" || path == "/index.html")) {
        send_response(client, 200, "OK", "text/html; charset=utf-8", kIndexHtml, std::strlen(kIndexHtml));
        return;
    }
    if (method == "GET" && (path == "/health" || path == "/api/health" || path == "/api/telemetry")) {
        send_json(client, 200, "OK", build_health_json(*engine));
        return;
    }
    if (method == "GET" && (path == "/v1/models" || path == "/api/models")) {
        send_json(client, 200, "OK", build_models_json(*engine));
        return;
    }
    if (method == "GET" && (path == "/v1/audio/voices" || path == "/api/voices")) {
        send_json(client, 200, "OK", build_voices_json(*engine));
        return;
    }
    if (method == "POST" && path == "/api/voices/reload") {
        engine->reload_presets();
        send_json(client, 200, "OK", build_health_json(*engine));
        return;
    }
    if (method == "POST" && path == "/api/phonemize") {
        std::string raw_txt;
        if (!json_get_string(body, "input", raw_txt))
            json_get_string(body, "text", raw_txt);
        std::string clean = haven_voice::sanitize_spoken_text(raw_txt);
        auto enc = haven_voice::encode_kokoro_tokens(clean);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"clean\":\"" << json_escape(clean) << "\","
           << "\"ipa\":\"" << json_escape(enc.ipa) << "\","
           << "\"token_count\":" << enc.tokens.size() << "}";
        send_json(client, 200, "OK", ss.str());
        return;
    }
    if (method == "POST" && (path == "/v1/audio/speech" || path == "/api/tts")) {
        haven_voice::SynthesisRequest sreq;
        json_get_string(body, "model", sreq.model);
        if (!json_get_string(body, "input", sreq.text))
            json_get_string(body, "text", sreq.text);
        json_get_string(body, "voice", sreq.voice);
        json_get_float(body, "speed", sreq.speed);
        json_get_float(body, "temperature", sreq.temperature);
        float seed_f = -1.0f;
        if (json_get_float(body, "seed", seed_f)) sreq.seed = static_cast<int64_t>(seed_f);
        std::string fmt = "wav";
        if (!json_get_string(body, "response_format", fmt))
            json_get_string(body, "format", fmt);
        fmt = to_lower_ascii(fmt);

        if (sreq.text.empty()) {
            send_json(client, 400, "Bad Request", "{\"ok\":false,\"error\":\"Missing 'input' text field.\"}");
            return;
        }

        auto res = engine->synthesize(sreq);
        if (!res.ok) {
            bool is_empty_input = res.error.find("empty") != std::string::npos || res.error.find("No speakable") != std::string::npos;
            send_json(client, is_empty_input ? 400 : 500,
                      is_empty_input ? "Bad Request" : "Internal Server Error",
                      "{\"ok\":false,\"error\":\"" + json_escape(res.error) + "\"}");
            return;
        }

        double rtf = (res.audio_sec > 1e-4) ? ((res.elapsed_ms / 1000.0) / res.audio_sec) : 0.0;
        std::ostringstream extra;
        extra << std::fixed << std::setprecision(3)
              << "X-Haven-Voice-Engine: haven-voice\r\n"
              << "X-Haven-Voice-Backend: " << res.backend << "\r\n"
              << "X-Haven-Voice-Voice: " << res.resolved_voice << "\r\n"
              << "X-Haven-Voice-Duration: " << res.audio_sec << "\r\n"
              << "X-Haven-Voice-RTF: " << rtf << "\r\n";

        if (fmt == "pcm") {
            auto bytes = haven_voice::encode_raw_pcm_16bit(res.pcm_24k);
            send_response(client, 200, "OK", "audio/pcm", bytes.data(), bytes.size(), extra.str());
        } else {
            auto bytes = haven_voice::encode_wav_16bit(res.pcm_24k, haven_voice::VoiceEngine::kSampleRate);
            send_response(client, 200, "OK", "audio/wav", bytes.data(), bytes.size(), extra.str());
        }
        return;
    }

    send_json(client, 404, "Not Found", "{\"ok\":false,\"error\":\"Unknown endpoint.\"}");
}

} // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 11440;
    std::string api_key;
    haven_voice::VoiceEngineConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (arg == "--host") host = next();
        else if (arg == "--port" || arg == "-p") port = std::atoi(next().c_str());
        else if (arg == "--models-dir") cfg.models_dir = next();
        else if (arg == "--phonon-dir") cfg.phonon_source = next();
        else if (arg == "--phonon-voices-dir") cfg.phonon_voice_dirs.emplace_back(next());
        else if (arg == "--piper-dir") cfg.piper_dir = next();
        else if (arg == "--threads" || arg == "-t") cfg.threads = std::atoi(next().c_str());
        else if (arg == "--api-key") api_key = next();
        else if (arg == "--help" || arg == "-h") {
            std::cout << "haven-voice-server v" HAVEN_VOICE_VERSION " (Multi-Model Sovereign Neural Speech Server)\n"
                      << "  --host <ip>               Bind IP (default: 127.0.0.1)\n"
                      << "  --port <port>             Listen port (default: 11440)\n"
                      << "  --models-dir <dir>        Kokoro-82M neural directory (default: auto-discover)\n"
                      << "  --phonon-dir <path>       Phonon HF folder or Ollama manifest (default: auto-discover)\n"
                      << "  --phonon-voices-dir <dir> Extra Phonon *.safetensors speaker folder\n"
                      << "  --piper-dir <dir>         Piper VITS *.onnx + *.onnx.json directory\n"
                      << "  --threads <int>           CPU inference threads (default: auto)\n"
                      << "  --api-key <key>           Optional Bearer API key\n";
            return 0;
        }
    }

    haven_voice::VoiceEngine engine;
    std::string err;
    if (!engine.initialize(cfg, err)) {
        std::cerr << "[haven-voice] ERROR: " << err << "\n";
        return 1;
    }

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "[haven-voice] WSAStartup failed.\n";
        return 1;
    }
#endif

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    socket_t srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == kInvalidSocket) {
        std::cerr << "[haven-voice] socket() failed.\n";
        return 1;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "[haven-voice] Failed to bind " << host << ":" << port << "\n";
        close_socket(srv);
        return 1;
    }
    if (listen(srv, 64) != 0) {
        std::cerr << "[haven-voice] listen() failed.\n";
        close_socket(srv);
        return 1;
    }
    g_listen_sock = srv;

    auto tel = engine.telemetry();
    std::cout << "==============================================================\n"
              << "  HAVEN VOICE C++20 SERVER v" HAVEN_VOICE_VERSION " - ONLINE (MULTI-MODEL)\n"
              << "  Endpoint : http://" << host << ":" << port << "\n";
    if (tel.phonon_loaded) {
        std::cout << "  Phonon   : Bare-Metal C++20/AVX2 (" << tel.phonon_voices << " voices, zero MLX) [" << tel.phonon_source << "]\n";
    }
    if (tel.kokoro_loaded) {
        std::cout << "  Kokoro   : Kokoro-82M ONNX (ORT " << tel.runtime_version << ", " << tel.base_voices << " voices + " << tel.custom_presets << " presets)\n";
    }
    if (tel.piper_loaded) {
        std::cout << "  Piper    : Piper VITS ONNX (" << tel.piper_voices << " voices)\n";
    }
    std::cout << "  SIMD     : AVX2/FMA " << (tel.avx2 ? "ENABLED" : "OFF") << " · 24 kHz Broadcast Mastering\n"
              << "==============================================================\n"
              << std::flush;

    while (g_running.load()) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        socket_t cli = accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == kInvalidSocket) {
            if (!g_running.load()) break;
            continue;
        }
        std::thread(handle_client, cli, &engine, &api_key).detach();
    }

    if (g_listen_sock != kInvalidSocket) {
        close_socket(g_listen_sock);
        g_listen_sock = kInvalidSocket;
    }
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
