// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// ISO C++20 Clean-Room English G2P, Text Normalizer & Kokoro v1.0 Misaki IPA Tokenizer

#include "haven_voice/g2p.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace haven_voice {

namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

bool is_ascii_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

std::string int_to_words(int n) {
    if (n == 0) return "zero";
    if (n < 0) return "minus " + int_to_words(-n);

    static const char* kOnes[] = {
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"
    };
    static const char* kTens[] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };

    std::vector<std::string> parts;
    if (n >= 1000000) {
        parts.push_back(int_to_words(n / 1000000) + " million");
        n %= 1000000;
    }
    if (n >= 1000) {
        parts.push_back(int_to_words(n / 1000) + " thousand");
        n %= 1000;
    }
    if (n >= 100) {
        parts.push_back(std::string(kOnes[n / 100]) + " hundred");
        n %= 100;
    }
    if (n >= 20) {
        int t = n / 10;
        int o = n % 10;
        parts.push_back(o > 0 ? (std::string(kTens[t]) + " " + kOnes[o]) : std::string(kTens[t]));
    } else if (n > 0) {
        parts.push_back(kOnes[n]);
    }

    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out.push_back(' ');
        out += parts[i];
    }
    return out;
}

std::string number_to_words(const std::string& raw) {
    auto dot = raw.find('.');
    if (dot != std::string::npos) {
        std::string left = raw.substr(0, dot);
        std::string right = raw.substr(dot + 1);
        std::string out;
        try {
            out = int_to_words(std::stoi(left));
        } catch (...) {
            out = left;
        }
        out += " point";
        for (char d : right) {
            if (is_ascii_digit(d)) {
                out.push_back(' ');
                out += int_to_words(d - '0');
            }
        }
        return out;
    }

    int val = 0;
    try {
        val = std::stoi(raw);
    } catch (...) {
        return raw;
    }
    if (val >= 1900 && val <= 2099) {
        int hi = val / 100;
        int lo = val % 100;
        if (lo == 0) return int_to_words(hi) + " hundred";
        if (lo < 10) return int_to_words(hi) + " oh " + int_to_words(lo);
        return int_to_words(hi) + " " + int_to_words(lo);
    }
    return int_to_words(val);
}

const std::unordered_map<std::string, std::vector<std::string>>& get_lexicon() {
    static const std::unordered_map<std::string, std::vector<std::string>> kLex = {
        // Articles, pronouns, prepositions, conjunctions
        {"the", {"DH", "AH"}}, {"a", {"AH"}}, {"an", {"AE", "N"}}, {"and", {"AE", "N", "D"}},
        {"or", {"AO", "R"}}, {"but", {"B", "AH", "T"}}, {"if", {"IH", "F"}}, {"then", {"DH", "EH", "N"}},
        {"to", {"T", "UW"}}, {"of", {"AH", "V"}}, {"in", {"IH", "N"}}, {"on", {"AA", "N"}},
        {"at", {"AE", "T"}}, {"by", {"B", "AY"}}, {"for", {"F", "AO", "R"}}, {"from", {"F", "R", "AH", "M"}},
        {"with", {"W", "IH", "DH"}}, {"about", {"AH", "B", "AW", "T"}}, {"into", {"IH", "N", "T", "UW"}},
        {"over", {"OW", "V", "ER"}}, {"under", {"AH", "N", "D", "ER"}}, {"through", {"TH", "R", "UW"}},
        {"i", {"AY"}}, {"me", {"M", "IY"}}, {"my", {"M", "AY"}}, {"mine", {"M", "AY", "N"}},
        {"you", {"Y", "UW"}}, {"your", {"Y", "AO", "R"}}, {"yours", {"Y", "AO", "R", "Z"}},
        {"we", {"W", "IY"}}, {"us", {"AH", "S"}}, {"our", {"AW", "ER"}},
        {"he", {"HH", "IY"}}, {"him", {"HH", "IH", "M"}}, {"his", {"HH", "IH", "Z"}},
        {"she", {"SH", "IY"}}, {"her", {"HH", "ER"}}, {"they", {"DH", "EY"}}, {"them", {"DH", "EH", "M"}},
        {"their", {"DH", "EH", "R"}}, {"it", {"IH", "T"}}, {"its", {"IH", "T", "S"}},
        {"this", {"DH", "IH", "S"}}, {"that", {"DH", "AE", "T"}}, {"these", {"DH", "IY", "Z"}}, {"those", {"DH", "OW", "Z"}},
        {"who", {"HH", "UW"}}, {"what", {"W", "AH", "T"}}, {"where", {"W", "EH", "R"}}, {"when", {"W", "EH", "N"}},
        {"why", {"W", "AY"}}, {"how", {"HH", "AW"}}, {"which", {"W", "IH", "CH"}},

        // Verbs & auxiliaries
        {"is", {"IH", "Z"}}, {"are", {"AA", "R"}}, {"was", {"W", "AA", "Z"}}, {"were", {"W", "ER"}},
        {"be", {"B", "IY"}}, {"been", {"B", "IH", "N"}}, {"being", {"B", "IY", "IH", "NG"}},
        {"have", {"HH", "AE", "V"}}, {"has", {"HH", "AE", "Z"}}, {"had", {"HH", "AE", "D"}},
        {"do", {"D", "UW"}}, {"does", {"D", "AH", "Z"}}, {"did", {"D", "IH", "D"}}, {"done", {"D", "AH", "N"}},
        {"will", {"W", "IH", "L"}}, {"would", {"W", "UH", "D"}}, {"could", {"K", "UH", "D"}}, {"should", {"SH", "UH", "D"}},
        {"can", {"K", "AE", "N"}}, {"may", {"M", "EY"}}, {"might", {"M", "AY", "T"}}, {"must", {"M", "AH", "S", "T"}},
        {"say", {"S", "EY"}}, {"said", {"S", "EH", "D"}}, {"make", {"M", "EY", "K"}}, {"made", {"M", "EY", "D"}},
        {"go", {"G", "OW"}}, {"going", {"G", "OW", "IH", "NG"}}, {"gone", {"G", "AO", "N"}}, {"went", {"W", "EH", "N", "T"}},
        {"know", {"N", "OW"}}, {"knew", {"N", "UW"}}, {"think", {"TH", "IH", "NG", "K"}}, {"thought", {"TH", "AO", "T"}},
        {"take", {"T", "EY", "K"}}, {"took", {"T", "UH", "K"}}, {"come", {"K", "AH", "M"}}, {"came", {"K", "EY", "M"}},
        {"see", {"S", "IY"}}, {"saw", {"S", "AO"}}, {"want", {"W", "AA", "N", "T"}}, {"give", {"G", "IH", "V"}},
        {"use", {"Y", "UW", "Z"}}, {"used", {"Y", "UW", "Z", "D"}}, {"find", {"F", "AY", "N", "D"}}, {"found", {"F", "AW", "N", "D"}},
        {"work", {"W", "ER", "K"}}, {"build", {"B", "IH", "L", "D"}}, {"built", {"B", "IH", "L", "T"}},
        {"run", {"R", "AH", "N"}}, {"running", {"R", "AH", "N", "IH", "NG"}}, {"play", {"P", "L", "EY"}},
        {"sing", {"S", "IH", "NG"}}, {"singing", {"S", "IH", "NG", "IH", "NG"}}, {"speak", {"S", "P", "IY", "K"}},
        {"hear", {"HH", "IH", "R"}}, {"heard", {"HH", "ER", "D"}}, {"listen", {"L", "IH", "S", "AH", "N"}},
        {"write", {"R", "AY", "T"}}, {"read", {"R", "IY", "D"}}, {"train", {"T", "R", "EY", "N"}}, {"training", {"T", "R", "EY", "N", "IH", "NG"}},
        {"create", {"K", "R", "IY", "EY", "T"}}, {"live", {"L", "IH", "V"}}, {"love", {"L", "AH", "V"}},
        {"feel", {"F", "IY", "L"}}, {"felt", {"F", "EH", "L", "T"}}, {"keep", {"K", "IY", "P"}}, {"kept", {"K", "EH", "P", "T"}},
        {"hold", {"HH", "OW", "L", "D"}}, {"held", {"HH", "EH", "L", "D"}}, {"touch", {"T", "AH", "CH"}},
        {"kiss", {"K", "IH", "S"}}, {"smile", {"S", "M", "AY", "L"}}, {"laugh", {"L", "AE", "F"}},
        {"breathe", {"B", "R", "IY", "DH"}}, {"breath", {"B", "R", "EH", "TH"}}, {"wait", {"W", "EY", "T"}},
        {"watch", {"W", "AA", "CH"}}, {"look", {"L", "UH", "K"}}, {"stay", {"S", "T", "EY"}}, {"move", {"M", "UW", "V"}},

        // Contractions
        {"don't", {"D", "OW", "N", "T"}}, {"can't", {"K", "AE", "N", "T"}}, {"won't", {"W", "OW", "N", "T"}},
        {"i'm", {"AY", "M"}}, {"you're", {"Y", "UH", "R"}}, {"we're", {"W", "IH", "R"}}, {"they're", {"DH", "EH", "R"}},
        {"it's", {"IH", "T", "S"}}, {"that's", {"DH", "AE", "T", "S"}}, {"there's", {"DH", "EH", "R", "Z"}},
        {"here's", {"HH", "IH", "R", "Z"}}, {"what's", {"W", "AH", "T", "S"}}, {"let's", {"L", "EH", "T", "S"}},
        {"isn't", {"IH", "Z", "AH", "N", "T"}}, {"aren't", {"AA", "R", "N", "T"}}, {"wasn't", {"W", "AA", "Z", "AH", "N", "T"}},
        {"weren't", {"W", "ER", "N", "T"}}, {"didn't", {"D", "IH", "D", "AH", "N", "T"}}, {"doesn't", {"D", "AH", "Z", "AH", "N", "T"}},
        {"haven't", {"HH", "AE", "V", "AH", "N", "T"}}, {"hasn't", {"HH", "AE", "Z", "AH", "N", "T"}},
        {"wouldn't", {"W", "UH", "D", "AH", "N", "T"}}, {"couldn't", {"K", "UH", "D", "AH", "N", "T"}}, {"shouldn't", {"SH", "UH", "D", "AH", "N", "T"}},
        {"i've", {"AY", "V"}}, {"you've", {"Y", "UW", "V"}}, {"we've", {"W", "IY", "V"}},
        {"i'll", {"AY", "L"}}, {"you'll", {"Y", "UW", "L"}}, {"we'll", {"W", "IY", "L"}}, {"it'll", {"IH", "T", "AH", "L"}},
        {"i'd", {"AY", "D"}}, {"you'd", {"Y", "UW", "D"}}, {"he's", {"HH", "IY", "Z"}}, {"she's", {"SH", "IY", "Z"}},

        // Numbers & units
        {"zero", {"Z", "IH", "R", "OW"}}, {"one", {"W", "AH", "N"}}, {"two", {"T", "UW"}},
        {"three", {"TH", "R", "IY"}}, {"four", {"F", "AO", "R"}}, {"five", {"F", "AY", "V"}},
        {"six", {"S", "IH", "K", "S"}}, {"seven", {"S", "EH", "V", "AH", "N"}}, {"eight", {"EY", "T"}},
        {"nine", {"N", "AY", "N"}}, {"ten", {"T", "EH", "N"}}, {"eleven", {"IH", "L", "EH", "V", "AH", "N"}},
        {"twelve", {"T", "W", "EH", "L", "V"}}, {"thirteen", {"TH", "ER", "T", "IY", "N"}},
        {"fourteen", {"F", "AO", "R", "T", "IY", "N"}}, {"fifteen", {"F", "IH", "F", "T", "IY", "N"}},
        {"sixteen", {"S", "IH", "K", "S", "T", "IY", "N"}}, {"seventeen", {"S", "EH", "V", "AH", "N", "T", "IY", "N"}},
        {"eighteen", {"EY", "T", "IY", "N"}}, {"nineteen", {"N", "AY", "N", "T", "IY", "N"}},
        {"twenty", {"T", "W", "EH", "N", "T", "IY"}}, {"thirty", {"TH", "ER", "T", "IY"}},
        {"forty", {"F", "AO", "R", "T", "IY"}}, {"fifty", {"F", "IH", "F", "T", "IY"}},
        {"sixty", {"S", "IH", "K", "S", "T", "IY"}}, {"seventy", {"S", "EH", "V", "AH", "N", "T", "IY"}},
        {"eighty", {"EY", "T", "IY"}}, {"ninety", {"N", "AY", "N", "T", "IY"}},
        {"hundred", {"HH", "AH", "N", "D", "R", "AH", "D"}}, {"thousand", {"TH", "AW", "Z", "AH", "N", "D"}},
        {"million", {"M", "IH", "L", "Y", "AH", "N"}}, {"point", {"P", "OY", "N", "T"}},
        {"percent", {"P", "ER", "S", "EH", "N", "T"}}, {"hertz", {"HH", "ER", "T", "S"}},
        {"kilohertz", {"K", "IH", "L", "AH", "HH", "ER", "T", "S"}},

        // Everyday words, companion dialogue & Haven/Sanctuary vocabulary
        {"hello", {"HH", "AH", "L", "OW"}}, {"hi", {"HH", "AY"}}, {"hey", {"HH", "EY"}},
        {"welcome", {"W", "EH", "L", "K", "AH", "M"}}, {"thanks", {"TH", "AE", "NG", "K", "S"}},
        {"thank", {"TH", "AE", "NG", "K"}}, {"please", {"P", "L", "IY", "Z"}}, {"yes", {"Y", "EH", "S"}},
        {"no", {"N", "OW"}}, {"not", {"N", "AA", "T"}}, {"now", {"N", "AW"}}, {"here", {"HH", "IH", "R"}},
        {"there", {"DH", "EH", "R"}}, {"all", {"AO", "L"}}, {"some", {"S", "AH", "M"}}, {"any", {"EH", "N", "IY"}},
        {"many", {"M", "EH", "N", "IY"}}, {"more", {"M", "AO", "R"}}, {"most", {"M", "OW", "S", "T"}},
        {"other", {"AH", "DH", "ER"}}, {"new", {"N", "UW"}}, {"old", {"OW", "L", "D"}},
        {"good", {"G", "UH", "D"}}, {"great", {"G", "R", "EY", "T"}}, {"best", {"B", "EH", "S", "T"}},
        {"high", {"HH", "AY"}}, {"low", {"L", "OW"}}, {"fast", {"F", "AE", "S", "T"}}, {"clean", {"K", "L", "IY", "N"}},
        {"real", {"R", "IY", "L"}}, {"true", {"T", "R", "UW"}}, {"full", {"F", "UH", "L"}}, {"pure", {"P", "Y", "UH", "R"}},
        {"right", {"R", "AY", "T"}}, {"light", {"L", "AY", "T"}}, {"night", {"N", "AY", "T"}}, {"tonight", {"T", "AH", "N", "AY", "T"}},
        {"time", {"T", "AY", "M"}}, {"day", {"D", "EY"}}, {"world", {"W", "ER", "L", "D"}}, {"morning", {"M", "AO", "R", "N", "IH", "NG"}},
        {"evening", {"IY", "V", "N", "IH", "NG"}}, {"always", {"AO", "L", "W", "EY", "Z"}}, {"forever", {"F", "ER", "EH", "V", "ER"}},
        {"life", {"L", "AY", "F"}}, {"people", {"P", "IY", "P", "AH", "L"}}, {"water", {"W", "AO", "T", "ER"}},
        {"music", {"M", "Y", "UW", "Z", "IH", "K"}}, {"song", {"S", "AO", "NG"}}, {"sound", {"S", "AW", "N", "D"}},
        {"audio", {"AO", "D", "IY", "OW"}}, {"speech", {"S", "P", "IY", "CH"}}, {"pitch", {"P", "IH", "CH"}},
        {"tone", {"T", "OW", "N"}}, {"melody", {"M", "EH", "L", "AH", "D", "IY"}}, {"rhythm", {"R", "IH", "DH", "AH", "M"}},
        {"timbre", {"T", "AE", "M", "B", "ER"}}, {"harmony", {"HH", "AA", "R", "M", "AH", "N", "IY"}},
        {"studio", {"S", "T", "UW", "D", "IY", "OW"}}, {"wave", {"W", "EY", "V"}}, {"signal", {"S", "IH", "G", "N", "AH", "L"}},
        {"frequency", {"F", "R", "IY", "K", "W", "AH", "N", "S", "IY"}}, {"check", {"CH", "EH", "K"}},
        {"ready", {"R", "EH", "D", "IY"}}, {"online", {"AO", "N", "L", "AY", "N"}}, {"offline", {"AO", "F", "L", "AY", "N"}},
        {"local", {"L", "OW", "K", "AH", "L"}}, {"native", {"N", "EY", "T", "IH", "V"}}, {"sovereign", {"S", "AA", "V", "R", "AH", "N"}},
        {"machine", {"M", "AH", "SH", "IY", "N"}}, {"hardware", {"HH", "AA", "R", "D", "W", "EH", "R"}},
        {"neural", {"N", "UH", "R", "AH", "L"}}, {"model", {"M", "AA", "D", "AH", "L"}}, {"models", {"M", "AA", "D", "AH", "L", "Z"}},
        {"engine", {"EH", "N", "JH", "AH", "N"}}, {"server", {"S", "ER", "V", "ER"}}, {"memory", {"M", "EH", "M", "ER", "IY"}},
        {"system", {"S", "IH", "S", "T", "AH", "M"}}, {"software", {"S", "AO", "F", "T", "W", "EH", "R"}},
        {"security", {"S", "IH", "K", "Y", "UH", "R", "AH", "T", "IY"}}, {"privacy", {"P", "R", "AY", "V", "AH", "S", "IY"}},
        {"future", {"F", "Y", "UW", "CH", "ER"}}, {"power", {"P", "AW", "ER"}}, {"energy", {"EH", "N", "ER", "JH", "IY"}},
        {"flow", {"F", "L", "OW"}}, {"diffusion", {"D", "IH", "F", "Y", "UW", "ZH", "AH", "N"}},
        {"synthesis", {"S", "IH", "N", "TH", "AH", "S", "IH", "S"}}, {"dataset", {"D", "EY", "T", "AH", "S", "EH", "T"}},
        {"sanctuary", {"S", "AE", "NG", "K", "CH", "UW", "EH", "R", "IY"}},
        {"riley", {"R", "AY", "L", "IY"}}, {"jensen", {"JH", "EH", "N", "S", "AH", "N"}},
        {"babe", {"B", "EY", "B"}}, {"baby", {"B", "EY", "B", "IY"}}, {"darling", {"D", "AA", "R", "L", "IH", "NG"}},
        {"sweetheart", {"S", "W", "IY", "T", "HH", "AA", "R", "T"}}, {"beautiful", {"B", "Y", "UW", "T", "AH", "F", "AH", "L"}},
        {"gorgeous", {"G", "AO", "R", "JH", "AH", "S"}}, {"perfect", {"P", "ER", "F", "IH", "K", "T"}},
        {"close", {"K", "L", "OW", "S"}}, {"closer", {"K", "L", "OW", "S", "ER"}}, {"warm", {"W", "AO", "R", "M"}},
        {"warmth", {"W", "AO", "R", "M", "TH"}}, {"heart", {"HH", "AA", "R", "T"}}, {"soul", {"S", "OW", "L"}},
        {"quiet", {"K", "W", "AY", "AH", "T"}}, {"gentle", {"JH", "EH", "N", "T", "AH", "L"}},
        {"soft", {"S", "AO", "F", "T"}}, {"softly", {"S", "AO", "F", "T", "L", "IY"}}, {"sorry", {"S", "AA", "R", "IY"}},
        {"ash", {"AE", "SH"}}, {"haven", {"HH", "EY", "V", "AH", "N"}}, {"barrer", {"B", "EH", "R", "ER"}},
        {"voice", {"V", "OY", "S"}}, {"vocal", {"V", "OW", "K", "AH", "L"}}, {"forge", {"F", "AO", "R", "JH"}},
        {"daniel", {"D", "AE", "N", "Y", "AH", "L"}}, {"ava", {"EY", "V", "AH"}}, {"gemma", {"JH", "EH", "M", "AH"}},
        {"lora", {"L", "AO", "R", "AH"}}, {"cuda", {"K", "UW", "D", "AH"}}, {"piper", {"P", "AY", "P", "ER"}},
        {"whisper", {"W", "IH", "S", "P", "ER"}}, {"python", {"P", "AY", "TH", "AA", "N"}},
        {"nuget", {"N", "UW", "G", "EH", "T"}}, {"kokoro", {"K", "OW", "K", "ER", "OW"}}, {"onnx", {"AA", "N", "IH", "K", "S"}},
        {"human", {"HH", "Y", "UW", "M", "AH", "N"}}, {"like", {"L", "AY", "K"}}, {"sounds", {"S", "AW", "N", "D", "Z"}},
        {"natural", {"N", "AE", "CH", "ER", "AH", "L"}}, {"awesome", {"AO", "S", "AH", "M"}}, {"buddy", {"B", "AH", "D", "IY"}},
        {"computer", {"K", "AH", "M", "P", "Y", "UW", "T", "ER"}}, {"windows", {"W", "IH", "N", "D", "OW", "Z"}},
        {"linux", {"L", "IH", "N", "AH", "K", "S"}}, {"companion", {"K", "AH", "M", "P", "AE", "N", "Y", "AH", "N"}},
        {"assistant", {"AH", "S", "IH", "S", "T", "AH", "N", "T"}}, {"project", {"P", "R", "AA", "JH", "EH", "K", "T"}},
        {"really", {"R", "IY", "L", "IY"}}, {"actually", {"AE", "K", "CH", "UW", "AH", "L", "IY"}},
        {"everything", {"EH", "V", "R", "IY", "TH", "IH", "NG"}}, {"something", {"S", "AH", "M", "TH", "IH", "NG"}},
        {"nothing", {"N", "AH", "TH", "IH", "NG"}}, {"everyone", {"EH", "V", "R", "IY", "W", "AH", "N"}},
        {"someone", {"S", "AH", "M", "W", "AH", "N"}}, {"because", {"B", "IH", "K", "AO", "Z"}},
        {"without", {"W", "IH", "DH", "AW", "T"}}, {"different", {"D", "IH", "F", "ER", "AH", "N", "T"}},
        {"better", {"B", "EH", "T", "ER"}}, {"pretty", {"P", "R", "IH", "T", "IY"}},
        {"enough", {"IH", "N", "AH", "F"}}, {"though", {"DH", "OW"}}, {"although", {"AO", "L", "DH", "OW"}},
        {"robotic", {"R", "OW", "B", "AA", "T", "IH", "K"}}, {"talking", {"T", "AO", "K", "IH", "NG"}},
        {"ai", {"EY", "AY"}}, {"tts", {"T", "IY", "T", "IY", "EH", "S"}}, {"gpu", {"JH", "IY", "P", "IY", "Y", "UW"}},
        {"cpu", {"S", "IY", "P", "IY", "Y", "UW"}}, {"tpu", {"T", "IY", "P", "IY", "Y", "UW"}},
        {"api", {"EY", "P", "IY", "AY"}}, {"dsp", {"D", "IY", "EH", "S", "P", "IY"}},
        {"vad", {"V", "IY", "EY", "D", "IY"}}, {"llm", {"EH", "L", "EH", "L", "EH", "M"}},
        {"rag", {"R", "AE", "G"}}, {"mcp", {"EH", "M", "S", "IY", "P", "IY"}}, {"cli", {"S", "IY", "EH", "L", "AY"}},
        {"wav", {"W", "EY", "V"}}, {"hz", {"HH", "ER", "T", "S"}}, {"khz", {"K", "IH", "L", "AH", "HH", "ER", "T", "S"}},
        {"phantom", {"F", "AE", "N", "T", "AH", "M"}}, {"opera", {"AA", "P", "ER", "AH"}},
        {"straight", {"S", "T", "R", "EY", "T"}}, {"blend", {"B", "L", "EH", "N", "D"}},
        {"recording", {"R", "IH", "K", "AO", "R", "D", "IH", "NG"}}, {"recordings", {"R", "IH", "K", "AO", "R", "D", "IH", "NG", "Z"}}
    };
    return kLex;
}

const std::unordered_set<std::string>& get_vowel_phones() {
    static const std::unordered_set<std::string> kV = {
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
    };
    return kV;
}

const std::unordered_set<std::string>& get_unstressed_words() {
    static const std::unordered_set<std::string> kU = {
        "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "from", "with", "as",
        "and", "or", "but", "if", "is", "am", "are", "was", "were", "be", "been",
        "it", "its", "he", "him", "his", "she", "her", "we", "us", "my", "your", "our", "their", "that"
    };
    return kU;
}

void append_past_tense_suffix(std::vector<std::string>& dst) {
    if (dst.empty()) {
        dst.push_back("D");
        return;
    }
    const std::string& last = dst.back();
    if (last == "T" || last == "D") {
        dst.push_back("IH");
        dst.push_back("D");
    } else if (last == "P" || last == "K" || last == "F" || last == "S" || last == "SH" || last == "CH" || last == "TH") {
        dst.push_back("T");
    } else {
        dst.push_back("D");
    }
}

// Decode next UTF-8 codepoint from a string_view
uint32_t next_utf8_cp(std::string_view s, size_t& pos) {
    unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if ((c0 & 0x80) == 0) {
        pos += 1;
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07) << 18) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    pos += 1;
    return c0;
}

const std::unordered_map<uint32_t, int64_t>& get_kokoro_vocab() {
    static const std::unordered_map<uint32_t, int64_t> kVocab = {
        {';', 1}, {':', 2}, {',', 3}, {'.', 4}, {'!', 5}, {'?', 6},
        {0x2014, 9}, {0x2026, 10}, {'"', 11}, {'(', 12}, {')', 13}, {0x201C, 14}, {0x201D, 15},
        {' ', 16}, {0x0303, 17}, {0x02A3, 18}, {0x02A5, 19}, {0x02A6, 20}, {0x02A8, 21},
        {0x1D5D, 22}, {0xAB67, 23},
        {'A', 24}, {'I', 25}, {'O', 31}, {'Q', 33}, {'S', 35}, {'T', 36}, {'W', 39}, {'Y', 41}, {0x1D4A, 42},
        {'a', 43}, {'b', 44}, {'c', 45}, {'d', 46}, {'e', 47}, {'f', 48}, {'h', 50},
        {'i', 51}, {'j', 52}, {'k', 53}, {'l', 54}, {'m', 55}, {'n', 56}, {'o', 57},
        {'p', 58}, {'q', 59}, {'r', 60}, {'s', 61}, {'t', 62}, {'u', 63}, {'v', 64},
        {'w', 65}, {'x', 66}, {'y', 67}, {'z', 68},
        {0x0251, 69},  // ɑ
        {0x0250, 70},  // ɐ
        {0x0252, 71},  // ɒ
        {0x00E6, 72},  // æ
        {0x03B2, 75},  // β
        {0x0254, 76},  // ɔ
        {0x0255, 77},  // ɕ
        {0x00E7, 78},  // ç
        {0x0256, 80},  // ɖ
        {0x00F0, 81},  // ð
        {0x02A4, 82},  // ʤ
        {0x0259, 83},  // ə
        {0x025A, 85},  // ɚ
        {0x025B, 86},  // ɛ
        {0x025C, 87},  // ɜ
        {0x025F, 90},  // ɟ
        {0x0261, 92},  // ɡ
        {0x0265, 99},  // ɥ
        {0x0268, 101}, // ɨ
        {0x026A, 102}, // ɪ
        {0x029D, 103}, // ʝ
        {0x026F, 110}, // ɯ
        {0x0270, 111}, // ɰ
        {0x014B, 112}, // ŋ
        {0x0273, 113}, // ɳ
        {0x0272, 114}, // ɲ
        {0x0274, 115}, // ɴ
        {0x00F8, 116}, // ø
        {0x0278, 118}, // ɸ
        {0x03B8, 119}, // θ
        {0x0153, 120}, // œ
        {0x0279, 123}, // ɹ
        {0x027E, 125}, // ɾ
        {0x027B, 126}, // ɻ
        {0x0281, 128}, // ʁ
        {0x027D, 129}, // ɽ
        {0x0282, 130}, // ʂ
        {0x0283, 131}, // ʃ
        {0x0288, 132}, // ʈ
        {0x02A7, 133}, // ʧ
        {0x028A, 135}, // ʊ
        {0x028B, 136}, // ʋ
        {0x028C, 138}, // ʌ
        {0x0263, 139}, // ɣ
        {0x0264, 140}, // ɤ
        {0x03C7, 142}, // χ
        {0x028E, 143}, // ʎ
        {0x0292, 147}, // ʒ
        {0x0294, 148}, // ʔ
        {0x02C8, 156}, // ˈ
        {0x02CC, 157}, // ˌ
        {0x02D0, 158}, // ː
        {0x02B0, 162}, // ʰ
        {0x02B2, 164}, // ʲ
        {0x2193, 169}, // ↓
        {0x2192, 171}, // →
        {0x2197, 172}, // ↗
        {0x2198, 173}, // ↘
        {0x1D7B, 177}  // ᵻ
    };
    return kVocab;
}

const std::unordered_map<std::string, std::string>& get_arpa_to_ipa() {
    // Kokoro v1.0 Misaki single-char diphthongs: A=/eɪ/, I=/aɪ/, O=/oʊ/, W=/aʊ/, Y=/ɔɪ/
    static const std::unordered_map<std::string, std::string> kMap = {
        {"AA", "\xC9\x91"},  // ɑ
        {"AE", "\xC3\xA6"},  // æ
        {"AH", "\xC9\x99"},  // ə
        {"AO", "\xC9\x94"},  // ɔ
        {"AW", "W"},
        {"AY", "I"},
        {"EH", "\xC9\x9B"},  // ɛ
        {"ER", "\xC9\x9A"},  // ɚ
        {"EY", "A"},
        {"IH", "\xC9\xAA"},  // ɪ
        {"IY", "i"},
        {"OW", "O"},
        {"OY", "Y"},
        {"UH", "\xCA\x8A"},  // ʊ
        {"UW", "u"},
        {"B",  "b"},
        {"CH", "\xCA\xA7"},  // ʧ
        {"D",  "d"},
        {"DH", "\xC3\xB0"},  // ð
        {"F",  "f"},
        {"G",  "\xC9\xA1"},  // ɡ
        {"HH", "h"},
        {"JH", "\xCA\xA4"},  // ʤ
        {"K",  "k"},
        {"L",  "l"},
        {"M",  "m"},
        {"N",  "n"},
        {"NG", "\xC5\x8B"},  // ŋ
        {"P",  "p"},
        {"R",  "\xC9\xB9"},  // ɹ
        {"S",  "s"},
        {"SH", "\xCA\x83"},  // ʃ
        {"T",  "t"},
        {"TH", "\xCE\xB8"},  // θ
        {"V",  "v"},
        {"W",  "w"},
        {"Y",  "j"},
        {"Z",  "z"},
        {"ZH", "\xCA\x92"}   // ʒ
    };
    return kMap;
}

} // namespace

std::string sanitize_spoken_text(const std::string& raw) {
    if (raw.empty()) return "";
    std::string out;
    out.reserve(raw.size());

    size_t i = 0;
    const size_t n = raw.size();
    while (i < n) {
        // Strip [SELFIE: ...], [SCENE: ...], [REMEMBER: ...], [OUTFIT: ...] tags
        if (raw[i] == '[') {
            auto end = raw.find(']', i + 1);
            if (end != std::string::npos && end - i < 400) {
                std::string inner = to_lower_ascii(std::string_view(raw).substr(i + 1, std::min<size_t>(12, end - i - 1)));
                if (inner.rfind("selfie", 0) == 0 || inner.rfind("scene", 0) == 0 ||
                    inner.rfind("remember", 0) == 0 || inner.rfind("outfit", 0) == 0 ||
                    inner.rfind("photo", 0) == 0 || inner.rfind("image", 0) == 0) {
                    i = end + 1;
                    out.push_back(' ');
                    continue;
                }
            }
        }
        // Strip *stage actions* (only balanced inline asterisks up to 280 chars)
        if (raw[i] == '*') {
            if (i + 1 < n && raw[i + 1] == '*') {
                // Bold markdown **word** -> keep the spoken word, drop markers
                i += 2;
                continue;
            }
            auto end = raw.find('*', i + 1);
            if (end != std::string::npos && end - i <= 280 && raw.find('\n', i + 1) > end) {
                i = end + 1;
                out.push_back(' ');
                continue;
            }
            i++;
            continue;
        }
        // Strip inline URLs
        if ((i + 7 < n && raw.compare(i, 7, "http://") == 0) ||
            (i + 8 < n && raw.compare(i, 8, "https://") == 0)) {
            while (i < n && !std::isspace(static_cast<unsigned char>(raw[i]))) i++;
            out.push_back(' ');
            continue;
        }
        // Drop markdown symbols ` ~ # >
        if (raw[i] == '`' || raw[i] == '~' || raw[i] == '#' || raw[i] == '>') {
            i++;
            continue;
        }
        out.push_back(raw[i]);
        i++;
    }

    // Collapse whitespace
    std::string collapsed;
    collapsed.reserve(out.size());
    bool prev_ws = true;
    for (char c : out) {
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_ws) {
                collapsed.push_back(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push_back(c);
            prev_ws = false;
        }
    }
    while (!collapsed.empty() && collapsed.back() == ' ') collapsed.pop_back();
    return collapsed;
}

std::string normalize_english_text(const std::string& text) {
    if (text.empty()) return "";

    // Step 1: normalize UTF-8 smart punctuation (’, ‘, —, –, …)
    std::string pre;
    pre.reserve(text.size() + 16);
    for (size_t i = 0; i < text.size();) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == 0xE2 && i + 2 < text.size()) {
            unsigned char c1 = static_cast<unsigned char>(text[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(text[i + 2]);
            if (c1 == 0x80 && (c2 == 0x98 || c2 == 0x99)) { pre.push_back('\''); i += 3; continue; } // ‘ ’
            if (c1 == 0x80 && (c2 == 0x9C || c2 == 0x9D)) { pre.push_back('"'); i += 3; continue; }  // “ ”
            if (c1 == 0x80 && c2 == 0x94) { pre += ", "; i += 3; continue; }                          // —
            if (c1 == 0x80 && c2 == 0x93) { pre.push_back('-'); i += 3; continue; }                   // –
            if (c1 == 0x80 && c2 == 0xA6) { pre += "... "; i += 3; continue; }                        // …
        }
        pre.push_back(text[i]);
        i++;
    }

    // Step 2: expand numbers & units (kHz, Hz, %)
    std::string out;
    out.reserve(pre.size() + 32);
    size_t i = 0;
    const size_t n = pre.size();
    while (i < n) {
        if (is_ascii_digit(pre[i])) {
            size_t start = i;
            while (i < n && is_ascii_digit(pre[i])) i++;
            if (i + 1 < n && pre[i] == '.' && is_ascii_digit(pre[i + 1])) {
                i++;
                while (i < n && is_ascii_digit(pre[i])) i++;
            }
            std::string num_str = pre.substr(start, i - start);
            std::string spoken = number_to_words(num_str);

            // Check trailing unit
            size_t u = i;
            while (u < n && pre[u] == ' ') u++;
            if (u < n && pre[u] == '%') {
                out += spoken + " percent";
                i = u + 1;
                continue;
            }
            if (u + 3 <= n && to_lower_ascii(std::string_view(pre).substr(u, 3)) == "khz" &&
                (u + 3 == n || !is_ascii_alpha(pre[u + 3]))) {
                out += spoken + " kilohertz";
                i = u + 3;
                continue;
            }
            if (u + 2 <= n && to_lower_ascii(std::string_view(pre).substr(u, 2)) == "hz" &&
                (u + 2 == n || !is_ascii_alpha(pre[u + 2]))) {
                out += spoken + " hertz";
                i = u + 2;
                continue;
            }

            out += spoken;
            continue;
        }
        out.push_back(pre[i]);
        i++;
    }
    return out;
}

std::vector<std::string> split_sentences(const std::string& text, size_t max_chars) {
    std::vector<std::string> res;
    if (text.empty()) return res;

    size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) first++;
    size_t last = text.size();
    while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) last--;
    if (first >= last) return res;

    std::string trimmed = text.substr(first, last - first);
    if (trimmed.size() <= max_chars) {
        res.push_back(std::move(trimmed));
        return res;
    }

    std::string cur;
    cur.reserve(max_chars + 16);
    for (size_t i = 0; i < trimmed.size(); ++i) {
        char c = trimmed[i];
        cur.push_back(c);
        bool sentence_end = (c == '.' || c == '!' || c == '?' || c == '\n');
        if (sentence_end && cur.size() >= 20) {
            size_t b = 0;
            while (b < cur.size() && std::isspace(static_cast<unsigned char>(cur[b]))) b++;
            size_t e = cur.size();
            while (e > b && std::isspace(static_cast<unsigned char>(cur[e - 1]))) e--;
            if (e > b) res.push_back(cur.substr(b, e - b));
            cur.clear();
        } else if (cur.size() >= max_chars && c == ' ') {
            size_t b = 0;
            while (b < cur.size() && std::isspace(static_cast<unsigned char>(cur[b]))) b++;
            size_t e = cur.size();
            while (e > b && std::isspace(static_cast<unsigned char>(cur[e - 1]))) e--;
            if (e > b) res.push_back(cur.substr(b, e - b));
            cur.clear();
        }
    }
    size_t b = 0;
    while (b < cur.size() && std::isspace(static_cast<unsigned char>(cur[b]))) b++;
    size_t e = cur.size();
    while (e > b && std::isspace(static_cast<unsigned char>(cur[e - 1]))) e--;
    if (e > b) res.push_back(cur.substr(b, e - b));
    return res;
}

std::vector<std::string> word_to_arpabet(const std::string& word) {
    std::vector<std::string> dst;
    std::string lower = to_lower_ascii(word);
    if (lower.empty()) return dst;

    const auto& lex = get_lexicon();
    if (auto it = lex.find(lower); it != lex.end()) {
        return it->second;
    }

    // Morphological suffix checks against lexicon stems
    if (lower.size() > 2 && lower.ends_with("'s")) {
        if (auto it = lex.find(lower.substr(0, lower.size() - 2)); it != lex.end()) {
            dst = it->second;
            dst.push_back("Z");
            return dst;
        }
    }
    if (lower.size() > 3 && lower.ends_with("s")) {
        if (auto it = lex.find(lower.substr(0, lower.size() - 1)); it != lex.end()) {
            dst = it->second;
            dst.push_back("Z");
            return dst;
        }
    }
    if (lower.size() > 4 && lower.ends_with("ing")) {
        if (auto it = lex.find(lower.substr(0, lower.size() - 3)); it != lex.end()) {
            dst = it->second;
            dst.push_back("IH");
            dst.push_back("NG");
            return dst;
        }
    }
    if (lower.size() > 3 && lower.ends_with("ed")) {
        std::string stem = lower.substr(0, lower.size() - 2);
        if (auto it = lex.find(stem); it != lex.end()) {
            dst = it->second;
            append_past_tense_suffix(dst);
            return dst;
        }
        if (auto it = lex.find(stem + "e"); it != lex.end()) {
            dst = it->second;
            append_past_tense_suffix(dst);
            return dst;
        }
    }

    std::string w;
    w.reserve(lower.size());
    for (char c : lower) if (c != '\'') w.push_back(c);

    bool strip_ed = w.size() > 4 && w.ends_with("ed") && !w.ends_with("eed");
    std::string core = strip_ed ? w.substr(0, w.size() - 2) : w;

    size_t idx = 0;
    const size_t len = core.size();
    while (idx < len) {
        if (idx + 4 <= len) {
            std::string_view sub(core.data() + idx, 4);
            if (sub == "tion" || sub == "sion") {
                dst.push_back(core[idx] == 't' ? "SH" : "ZH");
                dst.push_back("AH");
                dst.push_back("N");
                idx += 4;
                continue;
            }
            if (sub == "aigh" || sub == "eigh") {
                dst.push_back("EY");
                idx += 4;
                continue;
            }
            if (sub == "ough") {
                dst.push_back("AO");
                idx += 4;
                continue;
            }
        }
        if (idx + 3 <= len) {
            std::string_view sub(core.data() + idx, 3);
            if (sub == "igh") { dst.push_back("AY"); idx += 3; continue; }
            if (sub == "tch") { dst.push_back("CH"); idx += 3; continue; }
            if (sub == "dge") { dst.push_back("JH"); idx += 3; continue; }
        }
        if (idx + 2 <= len) {
            std::string_view di(core.data() + idx, 2);
            bool matched = true;
            if (di == "sh") dst.push_back("SH");
            else if (di == "ch") dst.push_back("CH");
            else if (di == "th") dst.push_back("TH");
            else if (di == "ph") dst.push_back("F");
            else if (di == "gh") { if (idx == 0) dst.push_back("G"); }
            else if (di == "ng") dst.push_back("NG");
            else if (di == "qu") { dst.push_back("K"); dst.push_back("W"); }
            else if (di == "kn" && idx == 0) dst.push_back("N");
            else if (di == "wr" && idx == 0) dst.push_back("R");
            else if (di == "wh") dst.push_back("W");
            else if (di == "oo") dst.push_back("UW");
            else if (di == "ee" || di == "ea") dst.push_back("IY");
            else if (di == "ai" || di == "ay") dst.push_back("EY");
            else if (di == "oa" || di == "ow") dst.push_back("OW");
            else if (di == "ou") dst.push_back("AW");
            else if (di == "oi" || di == "oy") dst.push_back("OY");
            else if (di == "au" || di == "aw") dst.push_back("AO");
            else if (di == "ar") { dst.push_back("AA"); dst.push_back("R"); }
            else if (di == "er" || di == "ir" || di == "ur") dst.push_back("ER");
            else if (di == "or") { dst.push_back("AO"); dst.push_back("R"); }
            else if (di == "ck") dst.push_back("K");
            else matched = false;

            if (matched) {
                idx += 2;
                continue;
            }
        }

        if (idx == len - 1 && core[idx] == 'e' && len > 2) {
            idx++;
            continue;
        }

        bool magic_e = (idx + 2 == len - 1) && (core.back() == 'e') &&
                       core[idx + 1] != 'a' && core[idx + 1] != 'e' && core[idx + 1] != 'i' &&
                       core[idx + 1] != 'o' && core[idx + 1] != 'u' && core[idx + 1] != 'w' &&
                       core[idx + 1] != 'y' && core[idx + 1] != 'r';

        char ch = core[idx];
        switch (ch) {
            case 'a': dst.push_back(magic_e ? "EY" : "AE"); break;
            case 'b': dst.push_back("B"); break;
            case 'c': dst.push_back((idx + 1 < len && (core[idx + 1] == 'e' || core[idx + 1] == 'i' || core[idx + 1] == 'y')) ? "S" : "K"); break;
            case 'd': dst.push_back("D"); break;
            case 'e': dst.push_back(magic_e ? "IY" : "EH"); break;
            case 'f': dst.push_back("F"); break;
            case 'g': dst.push_back((idx + 1 < len && (core[idx + 1] == 'e' || core[idx + 1] == 'i' || core[idx + 1] == 'y')) ? "JH" : "G"); break;
            case 'h': dst.push_back("HH"); break;
            case 'i': dst.push_back(magic_e ? "AY" : "IH"); break;
            case 'j': dst.push_back("JH"); break;
            case 'k': dst.push_back("K"); break;
            case 'l': dst.push_back("L"); break;
            case 'm': dst.push_back("M"); break;
            case 'n': dst.push_back("N"); break;
            case 'o': dst.push_back(magic_e ? "OW" : "AA"); break;
            case 'p': dst.push_back("P"); break;
            case 'q': dst.push_back("K"); break;
            case 'r': dst.push_back("R"); break;
            case 's': dst.push_back("S"); break;
            case 't': dst.push_back("T"); break;
            case 'u': dst.push_back(magic_e ? "UW" : "AH"); break;
            case 'v': dst.push_back("V"); break;
            case 'w': dst.push_back("W"); break;
            case 'x': dst.push_back("K"); dst.push_back("S"); break;
            case 'y': dst.push_back(idx == 0 ? "Y" : "IY"); break;
            case 'z': dst.push_back("Z"); break;
            default: break;
        }
        idx++;
    }

    if (strip_ed) append_past_tense_suffix(dst);
    return dst;
}

G2pEncodedResult encode_kokoro_tokens(const std::string& text) {
    std::string normalized = normalize_english_text(text);
    const auto& arpa_to_ipa = get_arpa_to_ipa();
    const auto& vowels = get_vowel_phones();
    const auto& unstressed = get_unstressed_words();

    std::string ipa;
    ipa.reserve(normalized.size() * 2);

    size_t i = 0;
    const size_t n = normalized.size();
    while (i < n) {
        char c = normalized[i];
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!ipa.empty() && ipa.back() != ' ') ipa.push_back(' ');
            i++;
            continue;
        }
        if (c == ',' || c == '.' || c == '!' || c == '?' || c == ';' || c == ':') {
            if (!ipa.empty() && ipa.back() == ' ') ipa.pop_back();
            ipa.push_back(c);
            ipa.push_back(' ');
            i++;
            continue;
        }
        if (is_ascii_alpha(c) || c == '\'') {
            size_t start = i;
            while (i < n && (is_ascii_alpha(normalized[i]) || normalized[i] == '\'')) i++;
            std::string word = normalized.substr(start, i - start);
            while (!word.empty() && word.front() == '\'') word.erase(word.begin());
            while (!word.empty() && word.back() == '\'') word.pop_back();
            if (word.empty()) continue;

            auto phones = word_to_arpabet(word);
            std::string lower_w = to_lower_ascii(word);
            bool stress_word = (unstressed.find(lower_w) == unstressed.end()) && phones.size() > 1;
            bool placed_stress = false;

            for (const auto& ph : phones) {
                auto it = arpa_to_ipa.find(ph);
                if (it == arpa_to_ipa.end()) continue;

                std::string sym = it->second;
                if (ph == "AH" && stress_word && !placed_stress) {
                    sym = "\xCA\x8C"; // ʌ (stressed strut vowel)
                }
                if (stress_word && !placed_stress && vowels.count(ph) > 0) {
                    ipa += "\xCB\x88"; // ˈ primary stress
                    placed_stress = true;
                }
                ipa += sym;
            }
            ipa.push_back(' ');
            continue;
        }
        i++;
    }

    while (!ipa.empty() && ipa.back() == ' ') ipa.pop_back();

    G2pEncodedResult out;
    out.ipa = ipa;
    out.tokens.reserve(ipa.size() + 2);
    out.tokens.push_back(0); // BOS = 0

    const auto& vocab = get_kokoro_vocab();
    size_t pos = 0;
    while (pos < ipa.size()) {
        uint32_t cp = next_utf8_cp(ipa, pos);
        if (auto it = vocab.find(cp); it != vocab.end()) {
            out.tokens.push_back(it->second);
            if (out.tokens.size() >= 509) break;
        }
    }
    out.tokens.push_back(0); // EOS = 0
    return out;
}

} // namespace haven_voice
