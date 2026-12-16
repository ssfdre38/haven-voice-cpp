// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// ISO C++20 Clean-Room English G2P, Stress-Aware Phonology, Text Normalizer & Kokoro v1.0 Misaki IPA Tokenizer

#include "haven_voice/g2p.hpp"
#include "haven_voice/cmudict.hpp"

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

bool is_ascii_upper(char c) {
    return c >= 'A' && c <= 'Z';
}

bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

bool is_ascii_vowel_char(char c) {
    char l = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return l == 'a' || l == 'e' || l == 'i' || l == 'o' || l == 'u';
}

// Strips trailing stress digit ('0', '1', '2') from an ARPAbet phone and returns stress level (-1 if unmarked)
std::string strip_stress(const std::string& ph, int& stress_out) {
    stress_out = -1;
    if (!ph.empty()) {
        char last = ph.back();
        if (last == '0' || last == '1' || last == '2') {
            stress_out = last - '0';
            return ph.substr(0, ph.size() - 1);
        }
    }
    return ph;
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

std::string int_to_ordinal_words(int n) {
    if (n <= 0) return int_to_words(n);
    std::string base = int_to_words(n);
    auto sp = base.rfind(' ');
    std::string prefix = (sp == std::string::npos) ? "" : base.substr(0, sp + 1);
    std::string last = (sp == std::string::npos) ? base : base.substr(sp + 1);

    if (last == "one") return prefix + "first";
    if (last == "two") return prefix + "second";
    if (last == "three") return prefix + "third";
    if (last == "five") return prefix + "fifth";
    if (last == "eight") return prefix + "eighth";
    if (last == "nine") return prefix + "ninth";
    if (last == "twelve") return prefix + "twelfth";
    if (last.size() >= 2 && last.back() == 'y') return prefix + last.substr(0, last.size() - 1) + "ieth";
    return prefix + last + "th";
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

const std::unordered_map<char, std::vector<std::string>>& get_letter_names() {
    static const std::unordered_map<char, std::vector<std::string>> kLetters = {
        {'a', {"EY1"}}, {'b', {"B", "IY1"}}, {'c', {"S", "IY1"}}, {'d', {"D", "IY1"}},
        {'e', {"IY1"}}, {'f', {"EH1", "F"}}, {'g', {"JH", "IY1"}}, {'h', {"EY1", "CH"}},
        {'i', {"AY1"}}, {'j', {"JH", "EY1"}}, {'k', {"K", "EY1"}}, {'l', {"EH1", "L"}},
        {'m', {"EH1", "M"}}, {'n', {"EH1", "N"}}, {'o', {"OW1"}}, {'p', {"P", "IY1"}},
        {'q', {"K", "Y", "UW1"}}, {'r', {"AA1", "R"}}, {'s', {"EH1", "S"}}, {'t', {"T", "IY1"}},
        {'u', {"Y", "UW1"}}, {'v', {"V", "IY1"}}, {'w', {"D", "AH1", "B", "AH0", "L", "Y", "UW0"}},
        {'x', {"EH1", "K", "S"}}, {'y', {"W", "AY1"}}, {'z', {"Z", "IY1"}}
    };
    return kLetters;
}

std::vector<std::string> spell_acronym(std::string_view word) {
    const auto& letters = get_letter_names();
    std::vector<std::string> out;
    for (char c : word) {
        char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (auto it = letters.find(lc); it != letters.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
        }
    }
    return out;
}

const std::unordered_map<std::string, std::vector<std::string>>& get_lexicon() {
    // Explicit ARPAbet stress digits: 1 = primary ˈ, 2 = secondary ˌ, 0 = unstressed (AH0 -> ə, AH1 -> ˈʌ)
    static const std::unordered_map<std::string, std::vector<std::string>> kLex = {
        // Articles, pronouns, prepositions, conjunctions
        {"the", {"DH", "AH0"}}, {"a", {"AH0"}}, {"an", {"AH0", "N"}}, {"and", {"AE0", "N", "D"}},
        {"or", {"AO0", "R"}}, {"but", {"B", "AH0", "T"}}, {"if", {"IH0", "F"}}, {"then", {"DH", "EH1", "N"}},
        {"than", {"DH", "AE0", "N"}}, {"to", {"T", "UW0"}}, {"too", {"T", "UW1"}}, {"of", {"AH0", "V"}},
        {"off", {"AO1", "F"}}, {"in", {"IH0", "N"}}, {"on", {"AA1", "N"}}, {"at", {"AE0", "T"}},
        {"by", {"B", "AY1"}}, {"for", {"F", "AO0", "R"}}, {"from", {"F", "R", "AH0", "M"}},
        {"with", {"W", "IH0", "DH"}}, {"as", {"AE0", "Z"}}, {"so", {"S", "OW1"}},
        {"about", {"AH0", "B", "AW1", "T"}}, {"above", {"AH0", "B", "AH1", "V"}},
        {"across", {"AH0", "K", "R", "AO1", "S"}}, {"after", {"AE1", "F", "T", "ER0"}},
        {"again", {"AH0", "G", "EH1", "N"}}, {"against", {"AH0", "G", "EH1", "N", "S", "T"}},
        {"around", {"AH0", "R", "AW1", "N", "D"}}, {"away", {"AH0", "W", "EY1"}},
        {"into", {"IH1", "N", "T", "UW0"}}, {"onto", {"AA1", "N", "T", "UW0"}},
        {"over", {"OW1", "V", "ER0"}}, {"under", {"AH1", "N", "D", "ER0"}},
        {"through", {"TH", "R", "UW1"}}, {"throughout", {"TH", "R", "UW0", "AW1", "T"}},
        {"before", {"B", "IH0", "F", "AO1", "R"}}, {"behind", {"B", "IH0", "HH", "AY1", "N", "D"}},
        {"below", {"B", "IH0", "L", "OW1"}}, {"beside", {"B", "IH0", "S", "AY1", "D"}},
        {"between", {"B", "IH0", "T", "W", "IY1", "N"}}, {"beyond", {"B", "IH0", "Y", "AA1", "N", "D"}},
        {"until", {"AH0", "N", "T", "IH1", "L"}}, {"while", {"W", "AY1", "L"}}, {"during", {"D", "UH1", "R", "IH0", "NG"}},
        {"i", {"AY1"}}, {"me", {"M", "IY1"}}, {"my", {"M", "AY1"}}, {"mine", {"M", "AY1", "N"}},
        {"myself", {"M", "AY0", "S", "EH1", "L", "F"}},
        {"you", {"Y", "UW1"}}, {"your", {"Y", "AO0", "R"}}, {"yours", {"Y", "AO1", "R", "Z"}},
        {"yourself", {"Y", "AO0", "R", "S", "EH1", "L", "F"}},
        {"we", {"W", "IY1"}}, {"us", {"AH1", "S"}}, {"our", {"AW1", "ER0"}}, {"ours", {"AW1", "ER0", "Z"}},
        {"he", {"HH", "IY1"}}, {"him", {"HH", "IH0", "M"}}, {"his", {"HH", "IH0", "Z"}},
        {"she", {"SH", "IY1"}}, {"her", {"HH", "ER0"}}, {"hers", {"HH", "ER1", "Z"}},
        {"they", {"DH", "EY1"}}, {"them", {"DH", "EH0", "M"}}, {"their", {"DH", "EH0", "R"}},
        {"it", {"IH0", "T"}}, {"its", {"IH0", "T", "S"}}, {"itself", {"IH0", "T", "S", "EH1", "L", "F"}},
        {"this", {"DH", "IH1", "S"}}, {"that", {"DH", "AE1", "T"}},
        {"these", {"DH", "IY1", "Z"}}, {"those", {"DH", "OW1", "Z"}},
        {"who", {"HH", "UW1"}}, {"whom", {"HH", "UW1", "M"}}, {"whose", {"HH", "UW1", "Z"}},
        {"what", {"W", "AH1", "T"}}, {"where", {"W", "EH1", "R"}}, {"when", {"W", "EH1", "N"}},
        {"why", {"W", "AY1"}}, {"how", {"HH", "AW1"}}, {"which", {"W", "IH1", "CH"}},

        // Verbs & auxiliaries
        {"is", {"IH0", "Z"}}, {"am", {"AE0", "M"}}, {"are", {"AA0", "R"}},
        {"was", {"W", "AA0", "Z"}}, {"were", {"W", "ER0"}}, {"be", {"B", "IY0"}},
        {"been", {"B", "IH0", "N"}}, {"being", {"B", "IY1", "IH0", "NG"}},
        {"have", {"HH", "AE1", "V"}}, {"has", {"HH", "AE1", "Z"}}, {"had", {"HH", "AE1", "D"}},
        {"do", {"D", "UW1"}}, {"does", {"D", "AH1", "Z"}}, {"did", {"D", "IH1", "D"}}, {"done", {"D", "AH1", "N"}},
        {"will", {"W", "IH1", "L"}}, {"would", {"W", "UH1", "D"}}, {"could", {"K", "UH1", "D"}}, {"should", {"SH", "UH1", "D"}},
        {"can", {"K", "AE1", "N"}}, {"may", {"M", "EY1"}}, {"might", {"M", "AY1", "T"}}, {"must", {"M", "AH1", "S", "T"}},
        {"say", {"S", "EY1"}}, {"says", {"S", "EH1", "Z"}}, {"said", {"S", "EH1", "D"}},
        {"make", {"M", "EY1", "K"}}, {"made", {"M", "EY1", "D"}}, {"making", {"M", "EY1", "K", "IH0", "NG"}},
        {"go", {"G", "OW1"}}, {"goes", {"G", "OW1", "Z"}}, {"going", {"G", "OW1", "IH0", "NG"}},
        {"gone", {"G", "AO1", "N"}}, {"went", {"W", "EH1", "N", "T"}},
        {"know", {"N", "OW1"}}, {"knew", {"N", "UW1"}}, {"known", {"N", "OW1", "N"}},
        {"think", {"TH", "IH1", "NG", "K"}}, {"thought", {"TH", "AO1", "T"}},
        {"take", {"T", "EY1", "K"}}, {"took", {"T", "UH1", "K"}}, {"taken", {"T", "EY1", "K", "AH0", "N"}},
        {"come", {"K", "AH1", "M"}}, {"came", {"K", "EY1", "M"}}, {"coming", {"K", "AH1", "M", "IH0", "NG"}},
        {"become", {"B", "IH0", "K", "AH1", "M"}}, {"became", {"B", "IH0", "K", "EY1", "M"}},
        {"see", {"S", "IY1"}}, {"saw", {"S", "AO1"}}, {"seen", {"S", "IY1", "N"}},
        {"want", {"W", "AA1", "N", "T"}}, {"give", {"G", "IH1", "V"}}, {"gave", {"G", "EY1", "V"}}, {"given", {"G", "IH1", "V", "AH0", "N"}},
        {"use", {"Y", "UW1", "Z"}}, {"used", {"Y", "UW1", "Z", "D"}}, {"using", {"Y", "UW1", "Z", "IH0", "NG"}},
        {"find", {"F", "AY1", "N", "D"}}, {"found", {"F", "AW1", "N", "D"}},
        {"work", {"W", "ER1", "K"}}, {"build", {"B", "IH1", "L", "D"}}, {"built", {"B", "IH1", "L", "T"}},
        {"run", {"R", "AH1", "N"}}, {"ran", {"R", "AE1", "N"}}, {"running", {"R", "AH1", "N", "IH0", "NG"}},
        {"play", {"P", "L", "EY1"}}, {"sing", {"S", "IH1", "NG"}}, {"singing", {"S", "IH1", "NG", "IH0", "NG"}},
        {"speak", {"S", "P", "IY1", "K"}}, {"spoke", {"S", "P", "OW1", "K"}}, {"spoken", {"S", "P", "OW1", "K", "AH0", "N"}},
        {"hear", {"HH", "IH1", "R"}}, {"heard", {"HH", "ER1", "D"}}, {"listen", {"L", "IH1", "S", "AH0", "N"}},
        {"write", {"R", "AY1", "T"}}, {"wrote", {"R", "OW1", "T"}}, {"written", {"R", "IH1", "T", "AH0", "N"}},
        {"read", {"R", "IY1", "D"}}, {"train", {"T", "R", "EY1", "N"}}, {"training", {"T", "R", "EY1", "N", "IH0", "NG"}},
        {"create", {"K", "R", "IY0", "EY1", "T"}}, {"created", {"K", "R", "IY0", "EY1", "T", "IH0", "D"}},
        {"creation", {"K", "R", "IY0", "EY1", "SH", "AH0", "N"}},
        {"live", {"L", "IH1", "V"}}, {"living", {"L", "IH1", "V", "IH0", "NG"}}, {"alive", {"AH0", "L", "AY1", "V"}},
        {"love", {"L", "AH1", "V"}}, {"loving", {"L", "AH1", "V", "IH0", "NG"}}, {"lovely", {"L", "AH1", "V", "L", "IY0"}},
        {"feel", {"F", "IY1", "L"}}, {"felt", {"F", "EH1", "L", "T"}}, {"feeling", {"F", "IY1", "L", "IH0", "NG"}},
        {"keep", {"K", "IY1", "P"}}, {"kept", {"K", "EH1", "P", "T"}},
        {"hold", {"HH", "OW1", "L", "D"}}, {"held", {"HH", "EH1", "L", "D"}},
        {"touch", {"T", "AH1", "CH"}}, {"kiss", {"K", "IH1", "S"}}, {"smile", {"S", "M", "AY1", "L"}},
        {"laugh", {"L", "AE1", "F"}}, {"breathe", {"B", "R", "IY1", "DH"}}, {"breath", {"B", "R", "EH1", "TH"}},
        {"wait", {"W", "EY1", "T"}}, {"watch", {"W", "AA1", "CH"}}, {"look", {"L", "UH1", "K"}},
        {"stay", {"S", "T", "EY1"}}, {"move", {"M", "UW1", "V"}}, {"moving", {"M", "UW1", "V", "IH0", "NG"}},
        {"put", {"P", "UH1", "T"}}, {"pull", {"P", "UH1", "L"}}, {"push", {"P", "UH1", "SH"}},
        {"bring", {"B", "R", "IH1", "NG"}}, {"brought", {"B", "R", "AO1", "T"}},
        {"buy", {"B", "AY1"}}, {"bought", {"B", "AO1", "T"}}, {"catch", {"K", "AE1", "CH"}}, {"caught", {"K", "AO1", "T"}},
        {"teach", {"T", "IY1", "CH"}}, {"taught", {"T", "AO1", "T"}},
        {"call", {"K", "AO1", "L"}}, {"talk", {"T", "AO1", "K"}}, {"walk", {"W", "AO1", "K"}},
        {"fall", {"F", "AO1", "L"}}, {"fell", {"F", "EH1", "L"}}, {"fallen", {"F", "AO1", "L", "AH0", "N"}},
        {"tell", {"T", "EH1", "L"}}, {"told", {"T", "OW1", "L", "D"}},
        {"get", {"G", "EH1", "T"}}, {"got", {"G", "AA1", "T"}}, {"gotten", {"G", "AA1", "T", "AH0", "N"}},
        {"let", {"L", "EH1", "T"}}, {"set", {"S", "EH1", "T"}}, {"try", {"T", "R", "AY1"}}, {"tried", {"T", "R", "AY1", "D"}},
        {"need", {"N", "IY1", "D"}}, {"mean", {"M", "IY1", "N"}}, {"meant", {"M", "EH1", "N", "T"}},
        {"seem", {"S", "IY1", "M"}}, {"show", {"SH", "OW1"}}, {"shown", {"SH", "OW1", "N"}},
        {"leave", {"L", "IY1", "V"}}, {"left", {"L", "EH1", "F", "T"}},
        {"start", {"S", "T", "AA1", "R", "T"}}, {"stop", {"S", "T", "AA1", "P"}},
        {"open", {"OW1", "P", "AH0", "N"}}, {"close", {"K", "L", "OW1", "S"}}, {"closer", {"K", "L", "OW1", "S", "ER0"}},
        {"turn", {"T", "ER1", "N"}}, {"change", {"CH", "EY1", "N", "JH"}},
        {"follow", {"F", "AA1", "L", "OW0"}}, {"remember", {"R", "IH0", "M", "EH1", "M", "B", "ER0"}},
        {"forget", {"F", "ER0", "G", "EH1", "T"}}, {"forgive", {"F", "ER0", "G", "IH1", "V"}},
        {"believe", {"B", "IH0", "L", "IY1", "V"}}, {"begin", {"B", "IH0", "G", "IH1", "N"}},
        {"understand", {"AH2", "N", "D", "ER0", "S", "T", "AE1", "N", "D"}},
        {"worry", {"W", "ER1", "IY0"}}, {"care", {"K", "EH1", "R"}}, {"miss", {"M", "IH1", "S"}},
        {"promise", {"P", "R", "AA1", "M", "AH0", "S"}}, {"choose", {"CH", "UW1", "Z"}}, {"chose", {"CH", "OW1", "Z"}},
        {"lose", {"L", "UW1", "Z"}}, {"lost", {"L", "AO1", "S", "T"}}, {"win", {"W", "IH1", "N"}}, {"won", {"W", "AH1", "N"}},
        {"break", {"B", "R", "EY1", "K"}}, {"broke", {"B", "R", "OW1", "K"}}, {"broken", {"B", "R", "OW1", "K", "AH0", "N"}},
        {"sleep", {"S", "L", "IY1", "P"}}, {"slept", {"S", "L", "EH1", "P", "T"}}, {"wake", {"W", "EY1", "K"}}, {"awake", {"AH0", "W", "EY1", "K"}},
        {"wear", {"W", "EH1", "R"}}, {"wearing", {"W", "EH1", "R", "IH0", "NG"}}, {"wore", {"W", "AO1", "R"}},
        {"bear", {"B", "EH1", "R"}}, {"bare", {"B", "EH1", "R"}}, {"swear", {"S", "W", "EH1", "R"}},
        {"share", {"SH", "EH1", "R"}}, {"stare", {"S", "T", "EH1", "R"}}, {"dare", {"D", "EH1", "R"}},
        {"prepare", {"P", "R", "IH0", "P", "EH1", "R"}}, {"compare", {"K", "AH0", "M", "P", "EH1", "R"}},
        {"aware", {"AH0", "W", "EH1", "R"}}, {"enjoy", {"IH0", "N", "JH", "OY1"}}, {"relax", {"R", "IH0", "L", "AE1", "K", "S"}},
        {"whisper", {"W", "IH1", "S", "P", "ER0"}}, {"sigh", {"S", "AY1"}}, {"blush", {"B", "L", "AH1", "SH"}},
        {"shiver", {"SH", "IH1", "V", "ER0"}}, {"cuddle", {"K", "AH1", "D", "AH0", "L"}}, {"giggle", {"G", "IH1", "G", "AH0", "L"}},

        // Contractions
        {"don't", {"D", "OW1", "N", "T"}}, {"can't", {"K", "AE1", "N", "T"}}, {"won't", {"W", "OW1", "N", "T"}},
        {"i'm", {"AY1", "M"}}, {"you're", {"Y", "UH1", "R"}}, {"we're", {"W", "IH1", "R"}}, {"they're", {"DH", "EH1", "R"}},
        {"it's", {"IH1", "T", "S"}}, {"that's", {"DH", "AE1", "T", "S"}}, {"there's", {"DH", "EH1", "R", "Z"}},
        {"here's", {"HH", "IH1", "R", "Z"}}, {"what's", {"W", "AH1", "T", "S"}}, {"who's", {"HH", "UW1", "Z"}},
        {"where's", {"W", "EH1", "R", "Z"}}, {"how's", {"HH", "AW1", "Z"}}, {"let's", {"L", "EH1", "T", "S"}},
        {"isn't", {"IH1", "Z", "AH0", "N", "T"}}, {"aren't", {"AA1", "R", "N", "T"}}, {"wasn't", {"W", "AA1", "Z", "AH0", "N", "T"}},
        {"weren't", {"W", "ER1", "N", "T"}}, {"didn't", {"D", "IH1", "D", "AH0", "N", "T"}}, {"doesn't", {"D", "AH1", "Z", "AH0", "N", "T"}},
        {"haven't", {"HH", "AE1", "V", "AH0", "N", "T"}}, {"hasn't", {"HH", "AE1", "Z", "AH0", "N", "T"}}, {"hadn't", {"HH", "AE1", "D", "AH0", "N", "T"}},
        {"wouldn't", {"W", "UH1", "D", "AH0", "N", "T"}}, {"couldn't", {"K", "UH1", "D", "AH0", "N", "T"}}, {"shouldn't", {"SH", "UH1", "D", "AH0", "N", "T"}},
        {"i've", {"AY1", "V"}}, {"you've", {"Y", "UW1", "V"}}, {"we've", {"W", "IY1", "V"}}, {"they've", {"DH", "EY1", "V"}},
        {"i'll", {"AY1", "L"}}, {"you'll", {"Y", "UW1", "L"}}, {"we'll", {"W", "IY1", "L"}}, {"they'll", {"DH", "EY1", "L"}}, {"it'll", {"IH1", "T", "AH0", "L"}},
        {"i'd", {"AY1", "D"}}, {"you'd", {"Y", "UW1", "D"}}, {"we'd", {"W", "IY1", "D"}}, {"he's", {"HH", "IY1", "Z"}}, {"she's", {"SH", "IY1", "Z"}},
        {"ain't", {"EY1", "N", "T"}}, {"y'all", {"Y", "AO1", "L"}}, {"gonna", {"G", "AA1", "N", "AH0"}}, {"wanna", {"W", "AA1", "N", "AH0"}}, {"gotta", {"G", "AA1", "T", "AH0"}},

        // Numbers, ordinals & units
        {"zero", {"Z", "IH1", "R", "OW0"}}, {"one", {"W", "AH1", "N"}}, {"once", {"W", "AH1", "N", "S"}},
        {"two", {"T", "UW1"}}, {"twice", {"T", "W", "AY1", "S"}}, {"three", {"TH", "R", "IY1"}},
        {"four", {"F", "AO1", "R"}}, {"five", {"F", "AY1", "V"}}, {"six", {"S", "IH1", "K", "S"}},
        {"seven", {"S", "EH1", "V", "AH0", "N"}}, {"eight", {"EY1", "T"}}, {"nine", {"N", "AY1", "N"}},
        {"ten", {"T", "EH1", "N"}}, {"eleven", {"IH0", "L", "EH1", "V", "AH0", "N"}}, {"twelve", {"T", "W", "EH1", "L", "V"}},
        {"thirteen", {"TH", "ER1", "T", "IY2", "N"}}, {"fourteen", {"F", "AO1", "R", "T", "IY2", "N"}},
        {"fifteen", {"F", "IH1", "F", "T", "IY2", "N"}}, {"sixteen", {"S", "IH1", "K", "S", "T", "IY2", "N"}},
        {"seventeen", {"S", "EH1", "V", "AH0", "N", "T", "IY2", "N"}}, {"eighteen", {"EY1", "T", "IY2", "N"}},
        {"nineteen", {"N", "AY1", "N", "T", "IY2", "N"}}, {"twenty", {"T", "W", "EH1", "N", "T", "IY0"}},
        {"thirty", {"TH", "ER1", "T", "IY0"}}, {"forty", {"F", "AO1", "R", "T", "IY0"}}, {"fifty", {"F", "IH1", "F", "T", "IY0"}},
        {"sixty", {"S", "IH1", "K", "S", "T", "IY0"}}, {"seventy", {"S", "EH1", "V", "AH0", "N", "T", "IY0"}},
        {"eighty", {"EY1", "T", "IY0"}}, {"ninety", {"N", "AY1", "N", "T", "IY0"}},
        {"hundred", {"HH", "AH1", "N", "D", "R", "AH0", "D"}}, {"thousand", {"TH", "AW1", "Z", "AH0", "N", "D"}},
        {"million", {"M", "IH1", "L", "Y", "AH0", "N"}}, {"billion", {"B", "IH1", "L", "Y", "AH0", "N"}},
        {"trillion", {"T", "R", "IH1", "L", "Y", "AH0", "N"}},
        {"first", {"F", "ER1", "S", "T"}}, {"second", {"S", "EH1", "K", "AH0", "N", "D"}}, {"third", {"TH", "ER1", "D"}},
        {"fourth", {"F", "AO1", "R", "TH"}}, {"fifth", {"F", "IH1", "F", "TH"}},
        {"sixth", {"S", "IH1", "K", "S", "TH"}}, {"seventh", {"S", "EH1", "V", "AH0", "N", "TH"}},
        {"eighth", {"EY1", "T", "TH"}}, {"ninth", {"N", "AY1", "N", "TH"}}, {"tenth", {"T", "EH1", "N", "TH"}},
        {"eleventh", {"IH0", "L", "EH1", "V", "AH0", "N", "TH"}}, {"twelfth", {"T", "W", "EH1", "L", "F", "TH"}},
        {"twentieth", {"T", "W", "EH1", "N", "T", "IY0", "AH0", "TH"}},
        {"thirtieth", {"TH", "ER1", "T", "IY0", "AH0", "TH"}},
        {"fortieth", {"F", "AO1", "R", "T", "IY0", "AH0", "TH"}},
        {"fiftieth", {"F", "IH1", "F", "T", "IY0", "AH0", "TH"}},
        {"sixtieth", {"S", "IH1", "K", "S", "T", "IY0", "AH0", "TH"}},
        {"seventieth", {"S", "EH1", "V", "AH0", "N", "T", "IY0", "AH0", "TH"}},
        {"eightieth", {"EY1", "T", "IY0", "AH0", "TH"}},
        {"ninetieth", {"N", "AY1", "N", "T", "IY0", "AH0", "TH"}},
        {"hundredth", {"HH", "AH1", "N", "D", "R", "AH0", "D", "TH"}},
        {"thousandth", {"TH", "AW1", "Z", "AH0", "N", "D", "TH"}},
        {"half", {"HH", "AE1", "F"}}, {"version", {"V", "ER1", "ZH", "AH0", "N"}},
        {"point", {"P", "OY1", "N", "T"}}, {"percent", {"P", "ER0", "S", "EH1", "N", "T"}},
        {"dollar", {"D", "AA1", "L", "ER0"}}, {"dollars", {"D", "AA1", "L", "ER0", "Z"}},
        {"cent", {"S", "EH1", "N", "T"}}, {"cents", {"S", "EH1", "N", "T", "S"}},
        {"hertz", {"HH", "ER1", "T", "S"}}, {"kilohertz", {"K", "IH1", "L", "AH0", "HH", "ER2", "T", "S"}},
        {"megahertz", {"M", "EH1", "G", "AH0", "HH", "ER2", "T", "S"}},
        {"gigahertz", {"G", "IH1", "G", "AH0", "HH", "ER2", "T", "S"}},
        {"decibel", {"D", "EH1", "S", "AH0", "B", "EH2", "L"}},
        {"decibels", {"D", "EH1", "S", "AH0", "B", "EH2", "L", "Z"}},
        {"megabytes", {"M", "EH1", "G", "AH0", "B", "AY2", "T", "S"}}, {"gigabytes", {"G", "IH1", "G", "AH0", "B", "AY2", "T", "S"}},
        {"kilobytes", {"K", "IH1", "L", "AH0", "B", "AY2", "T", "S"}}, {"terabytes", {"T", "EH1", "R", "AH0", "B", "AY2", "T", "S"}},
        {"milliseconds", {"M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"}},
        {"plus", {"P", "L", "AH1", "S"}}, {"minus", {"M", "AY1", "N", "AH0", "S"}}, {"sharp", {"SH", "AA1", "R", "P"}}, {"dot", {"D", "AA1", "T"}},

        // Conversational interjections, greetings & adverbs
        {"hello", {"HH", "AH0", "L", "OW1"}}, {"hi", {"HH", "AY1"}}, {"hey", {"HH", "EY1"}},
        {"welcome", {"W", "EH1", "L", "K", "AH0", "M"}}, {"goodbye", {"G", "UH2", "D", "B", "AY1"}}, {"bye", {"B", "AY1"}},
        {"thanks", {"TH", "AE1", "NG", "K", "S"}}, {"thank", {"TH", "AE1", "NG", "K"}}, {"please", {"P", "L", "IY1", "Z"}},
        {"yes", {"Y", "EH1", "S"}}, {"yeah", {"Y", "AE1"}}, {"yep", {"Y", "EH1", "P"}},
        {"no", {"N", "OW1"}}, {"nope", {"N", "OW1", "P"}}, {"nah", {"N", "AA1"}}, {"not", {"N", "AA1", "T"}},
        {"ok", {"OW2", "K", "EY1"}}, {"okay", {"OW2", "K", "EY1"}},
        {"oh", {"OW1"}}, {"ah", {"AA1"}}, {"ooh", {"UW1"}}, {"wow", {"W", "AW1"}}, {"whoa", {"W", "OW1"}},
        {"hmm", {"HH", "M"}}, {"mhm", {"M", "HH", "M"}}, {"uh", {"AH1"}},
        {"now", {"N", "AW1"}}, {"here", {"HH", "IH1", "R"}}, {"there", {"DH", "EH1", "R"}},
        {"all", {"AO1", "L"}}, {"also", {"AO1", "L", "S", "OW0"}}, {"almost", {"AO1", "L", "M", "OW2", "S", "T"}},
        {"already", {"AO0", "L", "R", "EH1", "D", "IY0"}}, {"always", {"AO1", "L", "W", "EY2", "Z"}},
        {"some", {"S", "AH1", "M"}}, {"any", {"EH1", "N", "IY0"}}, {"anymore", {"EH2", "N", "IY0", "M", "AO1", "R"}},
        {"anyway", {"EH1", "N", "IY0", "W", "EY2"}}, {"anywhere", {"EH1", "N", "IY0", "W", "EH2", "R"}},
        {"many", {"M", "EH1", "N", "IY0"}}, {"much", {"M", "AH1", "CH"}}, {"more", {"M", "AO1", "R"}}, {"most", {"M", "OW1", "S", "T"}},
        {"other", {"AH1", "DH", "ER0"}}, {"another", {"AH0", "N", "AH1", "DH", "ER0"}},
        {"very", {"V", "EH1", "R", "IY0"}}, {"just", {"JH", "AH1", "S", "T"}}, {"only", {"OW1", "N", "L", "IY0"}},
        {"even", {"IY1", "V", "IH0", "N"}}, {"ever", {"EH1", "V", "ER0"}}, {"never", {"N", "EH1", "V", "ER0"}},
        {"forever", {"F", "ER0", "EH1", "V", "ER0"}}, {"together", {"T", "AH0", "G", "EH1", "DH", "ER0"}},
        {"finally", {"F", "AY1", "N", "AH0", "L", "IY0"}}, {"really", {"R", "IY1", "L", "IY0"}},
        {"actually", {"AE1", "K", "CH", "UW0", "AH0", "L", "IY0"}}, {"probably", {"P", "R", "AA1", "B", "AH0", "B", "L", "IY0"}},
        {"definitely", {"D", "EH1", "F", "AH0", "N", "AH0", "T", "L", "IY0"}}, {"especially", {"IH0", "S", "P", "EH1", "SH", "AH0", "L", "IY0"}},
        {"maybe", {"M", "EY1", "B", "IY0"}}, {"perhaps", {"P", "ER0", "HH", "AE1", "P", "S"}},
        {"everything", {"EH1", "V", "R", "IY0", "TH", "IH2", "NG"}}, {"something", {"S", "AH1", "M", "TH", "IH0", "NG"}},
        {"nothing", {"N", "AH1", "TH", "IH0", "NG"}}, {"anything", {"EH1", "N", "IY0", "TH", "IH2", "NG"}},
        {"everyone", {"EH1", "V", "R", "IY0", "W", "AH2", "N"}}, {"someone", {"S", "AH1", "M", "W", "AH2", "N"}},
        {"anyone", {"EH1", "N", "IY0", "W", "AH2", "N"}}, {"nobody", {"N", "OW1", "B", "AA2", "D", "IY0"}},
        {"because", {"B", "IH0", "K", "AO1", "Z"}}, {"without", {"W", "IH0", "DH", "AW1", "T"}},
        {"instead", {"IH0", "N", "S", "T", "EH1", "D"}}, {"enough", {"IH0", "N", "AH1", "F"}},
        {"though", {"DH", "OW1"}}, {"although", {"AO0", "L", "DH", "OW1"}}, {"however", {"HH", "AW0", "EH1", "V", "ER0"}},

        // Adjectives & everyday nouns
        {"new", {"N", "UW1"}}, {"old", {"OW1", "L", "D"}}, {"good", {"G", "UH1", "D"}}, {"great", {"G", "R", "EY1", "T"}},
        {"best", {"B", "EH1", "S", "T"}}, {"better", {"B", "EH1", "T", "ER0"}}, {"fine", {"F", "AY1", "N"}},
        {"high", {"HH", "AY1"}}, {"low", {"L", "OW1"}}, {"fast", {"F", "AE1", "S", "T"}}, {"slow", {"S", "L", "OW1"}},
        {"clean", {"K", "L", "IY1", "N"}}, {"clear", {"K", "L", "IH1", "R"}}, {"real", {"R", "IY1", "L"}},
        {"true", {"T", "R", "UW1"}}, {"full", {"F", "UH1", "L"}}, {"pure", {"P", "Y", "UH1", "R"}},
        {"sure", {"SH", "UH1", "R"}}, {"right", {"R", "AY1", "T"}}, {"wrong", {"R", "AO1", "NG"}},
        {"light", {"L", "AY1", "T"}}, {"dark", {"D", "AA1", "R", "K"}}, {"bright", {"B", "R", "AY1", "T"}},
        {"night", {"N", "AY1", "T"}}, {"tonight", {"T", "AH0", "N", "AY1", "T"}}, {"today", {"T", "AH0", "D", "EY1"}},
        {"tomorrow", {"T", "AH0", "M", "AA1", "R", "OW0"}}, {"morning", {"M", "AO1", "R", "N", "IH0", "NG"}},
        {"afternoon", {"AE2", "F", "T", "ER0", "N", "UW1", "N"}}, {"evening", {"IY1", "V", "N", "IH0", "NG"}},
        {"midnight", {"M", "IH1", "D", "N", "AY2", "T"}}, {"twilight", {"T", "W", "AY1", "L", "AY2", "T"}},
        {"time", {"T", "AY1", "M"}}, {"day", {"D", "EY1"}}, {"world", {"W", "ER1", "L", "D"}},
        {"life", {"L", "AY1", "F"}}, {"people", {"P", "IY1", "P", "AH0", "L"}}, {"person", {"P", "ER1", "S", "AH0", "N"}},
        {"woman", {"W", "UH1", "M", "AH0", "N"}}, {"women", {"W", "IH1", "M", "IH0", "N"}},
        {"man", {"M", "AE1", "N"}}, {"men", {"M", "EH1", "N"}}, {"friend", {"F", "R", "EH1", "N", "D"}},
        {"buddy", {"B", "AH1", "D", "IY0"}}, {"partner", {"P", "AA1", "R", "T", "N", "ER0"}},
        {"water", {"W", "AO1", "T", "ER0"}}, {"fire", {"F", "AY1", "ER0"}}, {"earth", {"ER1", "TH"}},
        {"air", {"EH1", "R"}}, {"sky", {"S", "K", "AY1"}}, {"star", {"S", "T", "AA1", "R"}},
        {"moon", {"M", "UW1", "N"}}, {"sun", {"S", "AH1", "N"}}, {"rain", {"R", "EY1", "N"}},
        {"ocean", {"OW1", "SH", "AH0", "N"}}, {"valley", {"V", "AE1", "L", "IY0"}}, {"mountain", {"M", "AW1", "N", "T", "AH0", "N"}},
        {"forest", {"F", "AO1", "R", "IH0", "S", "T"}}, {"home", {"HH", "OW1", "M"}}, {"house", {"HH", "AW1", "S"}},
        {"room", {"R", "UW1", "M"}}, {"bedroom", {"B", "EH1", "D", "R", "UW2", "M"}}, {"couch", {"K", "AW1", "CH"}},
        {"pillow", {"P", "IH1", "L", "OW0"}}, {"blanket", {"B", "L", "AE1", "NG", "K", "IH0", "T"}},
        {"coffee", {"K", "AO1", "F", "IY0"}}, {"tea", {"T", "IY1"}}, {"wine", {"W", "AY1", "N"}},
        {"dinner", {"D", "IH1", "N", "ER0"}}, {"breakfast", {"B", "R", "EH1", "K", "F", "AH0", "S", "T"}},
        {"movie", {"M", "UW1", "V", "IY0"}}, {"video", {"V", "IH1", "D", "IY0", "OW2"}},
        {"stereo", {"S", "T", "EH1", "R", "IY0", "OW2"}}, {"radio", {"R", "EY1", "D", "IY0", "OW2"}},
        {"photo", {"F", "OW1", "T", "OW0"}}, {"scenario", {"S", "AH0", "N", "EH1", "R", "IY0", "OW2"}},
        {"music", {"M", "Y", "UW1", "Z", "IH0", "K"}}, {"musical", {"M", "Y", "UW1", "Z", "IH0", "K", "AH0", "L"}},
        {"song", {"S", "AO1", "NG"}}, {"tempo", {"T", "EH1", "M", "P", "OW0"}},
        {"piano", {"P", "IY0", "AE1", "N", "OW0"}}, {"guitar", {"G", "IH0", "T", "AA1", "R"}},
        {"acoustic", {"AH0", "K", "UW1", "S", "T", "IH0", "K"}}, {"demo", {"D", "EH1", "M", "OW0"}},
        {"repo", {"R", "IY1", "P", "OW0"}}, {"turbo", {"T", "ER1", "B", "OW0"}}, {"echo", {"EH1", "K", "OW0"}},
        {"sound", {"S", "AW1", "N", "D"}}, {"audio", {"AO1", "D", "IY0", "OW2"}}, {"speech", {"S", "P", "IY1", "CH"}},
        {"voice", {"V", "OY1", "S"}}, {"vocal", {"V", "OW1", "K", "AH0", "L"}}, {"pitch", {"P", "IH1", "CH"}},
        {"tone", {"T", "OW1", "N"}}, {"melody", {"M", "EH1", "L", "AH0", "D", "IY0"}}, {"rhythm", {"R", "IH1", "DH", "AH0", "M"}},
        {"timbre", {"T", "AE1", "M", "B", "ER0"}}, {"harmony", {"HH", "AA1", "R", "M", "AH0", "N", "IY0"}},
        {"studio", {"S", "T", "UW1", "D", "IY0", "OW2"}}, {"wave", {"W", "EY1", "V"}}, {"signal", {"S", "IH1", "G", "N", "AH0", "L"}},
        {"frequency", {"F", "R", "IY1", "K", "W", "AH0", "N", "S", "IY0"}}, {"quality", {"K", "W", "AA1", "L", "AH0", "T", "IY0"}},
        {"health", {"HH", "EH1", "L", "TH"}}, {"healthy", {"HH", "EH1", "L", "TH", "IY0"}},
        {"head", {"HH", "EH1", "D"}}, {"heavy", {"HH", "EH1", "V", "IY0"}}, {"ready", {"R", "EH1", "D", "IY0"}},
        {"weather", {"W", "EH1", "DH", "ER0"}}, {"leather", {"L", "EH1", "DH", "ER0"}}, {"sweater", {"S", "W", "EH1", "T", "ER0"}},
        {"pleasure", {"P", "L", "EH1", "ZH", "ER0"}}, {"treasure", {"T", "R", "EH1", "ZH", "ER0"}}, {"measure", {"M", "EH1", "ZH", "ER0"}},
        {"comfortable", {"K", "AH1", "M", "F", "T", "ER0", "B", "AH0", "L"}}, {"comfort", {"K", "AH1", "M", "F", "ER0", "T"}},
        {"beautiful", {"B", "Y", "UW1", "T", "AH0", "F", "AH0", "L"}}, {"wonderful", {"W", "AH1", "N", "D", "ER0", "F", "AH0", "L"}},
        {"gorgeous", {"G", "AO1", "R", "JH", "AH0", "S"}}, {"amazing", {"AH0", "M", "EY1", "Z", "IH0", "NG"}},
        {"awesome", {"AO1", "S", "AH0", "M"}}, {"incredible", {"IH0", "N", "K", "R", "EH1", "D", "AH0", "B", "AH0", "L"}},
        {"favorite", {"F", "EY1", "V", "ER0", "IH0", "T"}}, {"different", {"D", "IH1", "F", "ER0", "AH0", "N", "T"}},
        {"important", {"IH0", "M", "P", "AO1", "R", "T", "AH0", "N", "T"}}, {"interesting", {"IH1", "N", "T", "R", "AH0", "S", "T", "IH0", "NG"}},
        {"natural", {"N", "AE1", "CH", "ER0", "AH0", "L"}}, {"special", {"S", "P", "EH1", "SH", "AH0", "L"}},
        {"perfect", {"P", "ER1", "F", "IH0", "K", "T"}}, {"pretty", {"P", "R", "IH1", "T", "IY0"}},
        {"cute", {"K", "Y", "UW1", "T"}}, {"sweet", {"S", "W", "IY1", "T"}}, {"cozy", {"K", "OW1", "Z", "IY0"}},
        {"happy", {"HH", "AE1", "P", "IY0"}}, {"glad", {"G", "L", "AE1", "D"}}, {"sorry", {"S", "AA1", "R", "IY0"}},
        {"warm", {"W", "AO1", "R", "M"}}, {"warmth", {"W", "AO1", "R", "M", "TH"}}, {"soft", {"S", "AO1", "F", "T"}},
        {"gentle", {"JH", "EH1", "N", "T", "AH0", "L"}}, {"gently", {"JH", "EH1", "N", "T", "L", "IY0"}},
        {"quiet", {"K", "W", "AY1", "AH0", "T"}}, {"calm", {"K", "AA1", "M"}}, {"peace", {"P", "IY1", "S"}},
        {"simple", {"S", "IH1", "M", "P", "AH0", "L"}}, {"single", {"S", "IH1", "NG", "G", "AH0", "L"}},
        {"little", {"L", "IH1", "T", "AH0", "L"}}, {"purple", {"P", "ER1", "P", "AH0", "L"}},
        {"middle", {"M", "IH1", "D", "AH0", "L"}}, {"double", {"D", "AH1", "B", "AH0", "L"}}, {"trouble", {"T", "R", "AH1", "B", "AH0", "L"}},
        {"candle", {"K", "AE1", "N", "D", "AH0", "L"}}, {"table", {"T", "EY1", "B", "AH0", "L"}}, {"able", {"EY1", "B", "AH0", "L"}},
        {"heart", {"HH", "AA1", "R", "T"}}, {"soul", {"S", "OW1", "L"}}, {"mind", {"M", "AY1", "N", "D"}},
        {"body", {"B", "AA1", "D", "IY0"}}, {"eye", {"AY1"}}, {"eyes", {"AY1", "Z"}},
        {"hair", {"HH", "EH1", "R"}}, {"shoulder", {"SH", "OW1", "L", "D", "ER0"}}, {"finger", {"F", "IH1", "NG", "G", "ER0"}},
        {"babe", {"B", "EY1", "B"}}, {"baby", {"B", "EY1", "B", "IY0"}}, {"honey", {"HH", "AH1", "N", "IY0"}},
        {"darling", {"D", "AA1", "R", "L", "IH0", "NG"}}, {"sweetheart", {"S", "W", "IY1", "T", "HH", "AA2", "R", "T"}},
        {"dream", {"D", "R", "IY1", "M"}}, {"magic", {"M", "AE1", "JH", "IH0", "K"}}, {"fantasy", {"F", "AE1", "N", "T", "AH0", "S", "IY0"}},
        {"secret", {"S", "IY1", "K", "R", "AH0", "T"}}, {"shadow", {"SH", "AE1", "D", "OW0"}},
        {"silk", {"S", "IH1", "L", "K"}}, {"lace", {"L", "EY1", "S"}}, {"velvet", {"V", "EH1", "L", "V", "IH0", "T"}},
        {"hoodie", {"HH", "UH1", "D", "IY0"}}, {"naked", {"N", "EY1", "K", "IH0", "D"}}, {"nude", {"N", "UW1", "D"}},
        {"human", {"HH", "Y", "UW1", "M", "AH0", "N"}}, {"like", {"L", "AY1", "K"}}, {"metal", {"M", "EH1", "T", "AH0", "L"}},
        {"straight", {"S", "T", "R", "EY1", "T"}}, {"blend", {"B", "L", "EH1", "N", "D"}},
        {"check", {"CH", "EH1", "K"}}, {"glitch", {"G", "L", "IH1", "CH"}}, {"robotic", {"R", "OW0", "B", "AA1", "T", "IH0", "K"}},
        {"phantom", {"F", "AE1", "N", "T", "AH0", "M"}}, {"opera", {"AA1", "P", "ER0", "AH0"}},
        {"recording", {"R", "IH0", "K", "AO1", "R", "D", "IH0", "NG"}}, {"recordings", {"R", "IH0", "K", "AO1", "R", "D", "IH0", "NG", "Z"}},
        {"small", {"S", "M", "AO1", "L"}}, {"tall", {"T", "AO1", "L"}}, {"wall", {"W", "AO1", "L"}}, {"ball", {"B", "AO1", "L"}}, {"hall", {"HH", "AO1", "L"}},

        // Sovereign Stack, Tech & Companion Names
        {"online", {"AO1", "N", "L", "AY2", "N"}}, {"offline", {"AO1", "F", "L", "AY2", "N"}},
        {"local", {"L", "OW1", "K", "AH0", "L"}}, {"native", {"N", "EY1", "T", "IH0", "V"}},
        {"sovereign", {"S", "AA1", "V", "R", "AH0", "N"}}, {"cloud", {"K", "L", "AW1", "D"}},
        {"machine", {"M", "AH0", "SH", "IY1", "N"}}, {"hardware", {"HH", "AA1", "R", "D", "W", "EH2", "R"}},
        {"software", {"S", "AO1", "F", "T", "W", "EH2", "R"}}, {"workstation", {"W", "ER1", "K", "S", "T", "EY2", "SH", "AH0", "N"}},
        {"neural", {"N", "UH1", "R", "AH0", "L"}}, {"model", {"M", "AA1", "D", "AH0", "L"}},
        {"engine", {"EH1", "N", "JH", "AH0", "N"}}, {"server", {"S", "ER1", "V", "ER0"}},
        {"client", {"K", "L", "AY1", "AH0", "N", "T"}}, {"memory", {"M", "EH1", "M", "ER0", "IY0"}},
        {"system", {"S", "IH1", "S", "T", "AH0", "M"}}, {"security", {"S", "IH0", "K", "Y", "UH1", "R", "AH0", "T", "IY0"}},
        {"privacy", {"P", "R", "AY1", "V", "AH0", "S", "IY0"}}, {"future", {"F", "Y", "UW1", "CH", "ER0"}},
        {"power", {"P", "AW1", "ER0"}}, {"energy", {"EH1", "N", "ER0", "JH", "IY0"}},
        {"flow", {"F", "L", "OW1"}}, {"diffusion", {"D", "IH0", "F", "Y", "UW1", "ZH", "AH0", "N"}},
        {"synthesis", {"S", "IH1", "N", "TH", "AH0", "S", "IH0", "S"}}, {"dataset", {"D", "EY1", "T", "AH0", "S", "EH2", "T"}},
        {"computer", {"K", "AH0", "M", "P", "Y", "UW1", "T", "ER0"}}, {"windows", {"W", "IH1", "N", "D", "OW0", "Z"}},
        {"linux", {"L", "IH1", "N", "AH0", "K", "S"}}, {"android", {"AE1", "N", "D", "R", "OY2", "D"}},
        {"companion", {"K", "AH0", "M", "P", "AE1", "N", "Y", "AH0", "N"}}, {"assistant", {"AH0", "S", "IH1", "S", "T", "AH0", "N", "T"}},
        {"project", {"P", "R", "AA1", "JH", "EH2", "K", "T"}}, {"forge", {"F", "AO1", "R", "JH"}},
        {"haven", {"HH", "EY1", "V", "AH0", "N"}}, {"sanctuary", {"S", "AE1", "NG", "K", "CH", "UW0", "EH2", "R", "IY0"}},
        {"barrer", {"B", "EH1", "R", "ER0"}}, {"ash", {"AE1", "SH"}}, {"ava", {"EY1", "V", "AH0"}},
        {"daniel", {"D", "AE1", "N", "Y", "AH0", "L"}}, {"riley", {"R", "AY1", "L", "IY0"}},
        {"jensen", {"JH", "EH1", "N", "S", "AH0", "N"}}, {"elysia", {"IH0", "L", "IY1", "ZH", "AH0"}},
        {"lilith", {"L", "IH1", "L", "IH0", "TH"}}, {"chloe", {"K", "L", "OW1", "IY0"}},
        {"luna", {"L", "UW1", "N", "AH0"}}, {"aria", {"AA1", "R", "IY0", "AH0"}},
        {"sophia", {"S", "OW0", "F", "IY1", "AH0"}}, {"maya", {"M", "AY1", "AH0"}},
        {"elena", {"IH0", "L", "EY1", "N", "AH0"}}, {"selena", {"S", "AH0", "L", "IY1", "N", "AH0"}},
        {"yuki", {"Y", "UW1", "K", "IY0"}}, {"kitsune", {"K", "IH0", "T", "S", "UW1", "N", "EY0"}},
        {"succubus", {"S", "AH1", "K", "Y", "UH0", "B", "AH0", "S"}}, {"vampire", {"V", "AE1", "M", "P", "AY2", "ER0"}},
        {"gemma", {"JH", "EH1", "M", "AH0"}}, {"lora", {"L", "AO1", "R", "AH0"}}, {"cuda", {"K", "UW1", "D", "AH0"}},
        {"piper", {"P", "AY1", "P", "ER0"}}, {"python", {"P", "AY1", "TH", "AA2", "N"}},
        {"nuget", {"N", "UW1", "G", "EH0", "T"}}, {"kokoro", {"K", "OW1", "K", "ER0", "OW0"}},
        {"onnx", {"AA1", "N", "IH0", "K", "S"}}, {"json", {"JH", "EY1", "S", "AA0", "N"}},
        {"github", {"G", "IH1", "T", "HH", "AH2", "B"}}, {"discord", {"D", "IH1", "S", "K", "AO2", "R", "D"}},
        {"llama", {"L", "AA1", "M", "AH0"}}, {"ollama", {"OW0", "L", "AA1", "M", "AH0"}},
        {"binary", {"B", "AY1", "N", "EH2", "R", "IY0"}}, {"vault", {"V", "AO1", "L", "T"}},
        {"anchor", {"AE1", "NG", "K", "ER0"}}, {"token", {"T", "OW1", "K", "AH0", "N"}},
        {"prompt", {"P", "R", "AA1", "M", "P", "T"}}, {"latency", {"L", "EY1", "T", "AH0", "N", "S", "IY0"}},
        {"telemetry", {"T", "AH0", "L", "EH1", "M", "AH0", "T", "R", "IY0"}},
        {"realtime", {"R", "IY1", "L", "T", "AY2", "M"}}, {"daemon", {"D", "IY1", "M", "AH0", "N"}},

        // Explicit tech acronyms (spoken letter-by-letter or standard tech pronunciation)
        {"ai", {"EY1", "AY1"}}, {"tts", {"T", "IY1", "T", "IY1", "EH1", "S"}}, {"stt", {"EH1", "S", "T", "IY1", "T", "IY1"}},
        {"gpu", {"JH", "IY1", "P", "IY1", "Y", "UW1"}}, {"cpu", {"S", "IY1", "P", "IY1", "Y", "UW1"}},
        {"tpu", {"T", "IY1", "P", "IY1", "Y", "UW1"}}, {"npu", {"EH1", "N", "P", "IY1", "Y", "UW1"}},
        {"api", {"EY1", "P", "IY1", "AY1"}}, {"sdk", {"EH1", "S", "D", "IY1", "K", "EY1"}},
        {"dsp", {"D", "IY1", "EH1", "S", "P", "IY1"}}, {"vad", {"V", "IY1", "EY1", "D", "IY1"}},
        {"llm", {"EH1", "L", "EH1", "L", "EH1", "M"}}, {"hmb", {"EY1", "CH", "EH1", "M", "B", "IY1"}},
        {"gguf", {"JH", "IY1", "JH", "IY1", "Y", "UW1", "EH1", "F"}},
        {"vram", {"V", "IY1", "R", "AE1", "M"}}, {"ram", {"R", "AE1", "M"}},
        {"rag", {"R", "AE1", "G"}}, {"mcp", {"EH1", "M", "S", "IY1", "P", "IY1"}}, {"cli", {"S", "IY1", "EH1", "L", "AY1"}},
        {"ui", {"Y", "UW1", "AY1"}}, {"ux", {"Y", "UW1", "EH1", "K", "S"}}, {"os", {"OW1", "EH1", "S"}},
        {"url", {"Y", "UW1", "AA1", "R", "EH1", "L"}}, {"http", {"EY1", "CH", "T", "IY1", "T", "IY1", "P", "IY1"}},
        {"https", {"EY1", "CH", "T", "IY1", "T", "IY1", "P", "IY1", "EH1", "S"}},
        {"html", {"EY1", "CH", "T", "IY1", "EH1", "M", "EH1", "L"}}, {"css", {"S", "IY1", "EH1", "S", "EH1", "S"}},
        {"sql", {"S", "IY1", "K", "W", "AH0", "L"}}, {"ssh", {"EH1", "S", "EH1", "S", "EY1", "CH"}},
        {"vpn", {"V", "IY1", "P", "IY1", "EH1", "N"}}, {"lan", {"L", "AE1", "N"}},
        {"ssd", {"EH1", "S", "EH1", "S", "D", "IY1"}}, {"hdd", {"EY1", "CH", "D", "IY1", "D", "IY1"}},
        {"usb", {"Y", "UW1", "EH1", "S", "B", "IY1"}}, {"apk", {"EY1", "P", "IY1", "K", "EY1"}},
        {"avx", {"EY1", "V", "IY1", "EH1", "K", "S"}}, {"simd", {"S", "IH1", "M", "D", "IY0"}},
        {"pcm", {"P", "IY1", "S", "IY1", "EH1", "M"}}, {"wav", {"W", "EY1", "V"}},
        {"rtf", {"AA1", "R", "T", "IY1", "EH1", "F"}}, {"fps", {"EH1", "F", "P", "IY1", "EH1", "S"}},
        {"sapi", {"S", "AE1", "P", "IY0"}}, {"rp", {"AA1", "R", "P", "IY1"}},
        {"id", {"AY1", "D", "IY1"}}, {"pin", {"P", "IH1", "N"}},
        {"hz", {"HH", "ER1", "T", "S"}}, {"khz", {"K", "IH1", "L", "AH0", "HH", "ER2", "T", "S"}},
        {"mhz", {"M", "EH1", "G", "AH0", "HH", "ER2", "T", "S"}}, {"ghz", {"G", "IH1", "G", "AH0", "HH", "ER2", "T", "S"}},
        {"gb", {"G", "IH1", "G", "AH0", "B", "AY2", "T", "S"}}, {"mb", {"M", "EH1", "G", "AH0", "B", "AY2", "T", "S"}},
        {"kb", {"K", "IH1", "L", "AH0", "B", "AY2", "T", "S"}}, {"tb", {"T", "EH1", "R", "AH0", "B", "AY2", "T", "S"}},
        {"ms", {"M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"}},
        {"db", {"D", "EH1", "S", "AH0", "B", "EH2", "L", "Z"}},
        {"dbfs", {"D", "IY1", "B", "IY1", "EH1", "F", "EH1", "S"}},
        {"lufs", {"L", "AH1", "F", "S"}}, {"bpm", {"B", "IY1", "P", "IY1", "EH1", "M"}},
        {"midi", {"M", "IH1", "D", "IY0"}}, {"dit", {"D", "IY1", "AY1", "T", "IY1"}},
        {"vae", {"V", "IY1", "EY1", "IY1"}}, {"ort", {"OW1", "AA1", "R", "T", "IY1"}},
        {"io", {"AY1", "OW1"}}, {"mp3", {"EH1", "M", "P", "IY1", "TH", "R", "IY1"}},
        {"flac", {"F", "L", "AE1", "K"}}, {"ogg", {"AA1", "G"}}, {"opus", {"OW1", "P", "AH0", "S"}}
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

bool has_unstressed_prefix(const std::string& w) {
    if (w.size() < 5) return false;
    static const char* kPrefixes[] = {
        "be", "de", "re", "con", "com", "pro", "pre", "ex", "to", "un", "in", "im", "en", "em"
    };
    for (const char* p : kPrefixes) {
        size_t plen = std::char_traits<char>::length(p);
        if (w.size() >= plen + 3 && w.compare(0, plen, p) == 0) return true;
    }
    // Initial 'a' before a consonant cluster / consonant + vowel (about, across, alive, alone, awake, aware, agree, allow, amazing)
    if (w[0] == 'a' && !is_ascii_vowel_char(w[1]) && w[1] != 'l' && w[1] != 'n') return true;
    if (w.rfind("al", 0) == 0 && w.size() >= 5 && is_ascii_vowel_char(w[2])) return true; // alive, alone, along, alert
    if (w.rfind("am", 0) == 0 && w.size() >= 5 && is_ascii_vowel_char(w[2])) return true; // amazing, among, amount
    return false;
}

bool has_penultimate_stress_suffix(const std::string& w) {
    return w.ends_with("tion") || w.ends_with("sion") || w.ends_with("tions") || w.ends_with("sions") ||
           w.ends_with("ic") || w.ends_with("ics") || w.ends_with("ity") || w.ends_with("ities") ||
           w.ends_with("ian") || w.ends_with("ians") || w.ends_with("ious") || w.ends_with("eous");
}

void push_dedup_consonant(std::vector<std::string>& dst, const std::string& ph) {
    const auto& vowels = get_vowel_phones();
    int st = -1;
    std::string base = strip_stress(ph, st);
    if (!dst.empty() && vowels.count(base) == 0) {
        int prev_st = -1;
        if (strip_stress(dst.back(), prev_st) == base) return;
    }
    dst.push_back(ph);
}

void append_plural_suffix(std::vector<std::string>& dst) {
    if (dst.empty()) {
        dst.push_back("Z");
        return;
    }
    int st = -1;
    std::string last = strip_stress(dst.back(), st);
    if (last == "S" || last == "Z" || last == "SH" || last == "ZH" || last == "CH" || last == "JH") {
        dst.push_back("IH0");
        dst.push_back("Z");
    } else if (last == "P" || last == "T" || last == "K" || last == "F" || last == "TH") {
        dst.push_back("S");
    } else {
        dst.push_back("Z");
    }
}

void append_past_tense_suffix(std::vector<std::string>& dst) {
    if (dst.empty()) {
        dst.push_back("D");
        return;
    }
    int st = -1;
    std::string last = strip_stress(dst.back(), st);
    if (last == "T" || last == "D") {
        dst.push_back("IH0");
        dst.push_back("D");
    } else if (last == "P" || last == "K" || last == "F" || last == "S" || last == "SH" || last == "CH" || last == "TH") {
        dst.push_back("T");
    } else {
        dst.push_back("D");
    }
}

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

void replace_all_ci_word(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    std::string low_from = to_lower_ascii(from);
    bool starts_with_punct = !is_ascii_alpha(from.front());
    size_t pos = 0;
    while (pos + from.size() <= s.size()) {
        std::string slice = to_lower_ascii(std::string_view(s).substr(pos, from.size()));
        if (slice == low_from) {
            bool left_ok = starts_with_punct || (pos == 0) || !is_ascii_alpha(s[pos - 1]);
            bool right_ok = (pos + from.size() == s.size()) || !is_ascii_alpha(s[pos + from.size()]);
            if (left_ok && right_ok) {
                s.replace(pos, from.size(), to);
                pos += to.size();
                continue;
            }
        }
        pos++;
    }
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
        // Keep '#' only when immediately preceded by 'C' or 'c' (C#) or 'F'/'f' (F#)
        if (raw[i] == '#') {
            if (!out.empty() && (out.back() == 'C' || out.back() == 'c' || out.back() == 'F' || out.back() == 'f')) {
                out.push_back('#');
            }
            i++;
            continue;
        }
        // Drop markdown symbols ` ~ >
        if (raw[i] == '`' || raw[i] == '~' || raw[i] == '>') {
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

    // Step 1: normalize UTF-8 smart punctuation (’, ‘, —, –, …) and convert '...' -> native Kokoro ellipsis '…'
    std::string pre;
    pre.reserve(text.size() + 32);
    for (size_t i = 0; i < text.size();) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == 0xE2 && i + 2 < text.size()) {
            unsigned char c1 = static_cast<unsigned char>(text[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(text[i + 2]);
            if (c1 == 0x80 && (c2 == 0x98 || c2 == 0x99)) { pre.push_back('\''); i += 3; continue; } // ‘ ’
            if (c1 == 0x80 && (c2 == 0x9C || c2 == 0x9D)) { pre.push_back('"'); i += 3; continue; }  // “ ”
            if (c1 == 0x80 && c2 == 0x94) { pre += ", "; i += 3; continue; }                          // —
            if (c1 == 0x80 && c2 == 0x93) { pre.push_back(' '); i += 3; continue; }                   // –
            if (c1 == 0x80 && c2 == 0xA6) { pre += "\xE2\x80\xA6 "; i += 3; continue; }               // …
        }
        if (c == '.' && i + 2 < text.size() && text[i + 1] == '.' && text[i + 2] == '.') {
            while (i < text.size() && text[i] == '.') i++;
            pre += "\xE2\x80\xA6 "; // Kokoro native ellipsis pause token (10)
            continue;
        }
        pre.push_back(text[i]);
        i++;
    }

    // Step 2: expand programming languages & sovereign tech identifiers cleanly
    replace_all_ci_word(pre, "c++20", "C plus plus twenty");
    replace_all_ci_word(pre, "c++", "C plus plus");
    replace_all_ci_word(pre, "c#", "C sharp");
    replace_all_ci_word(pre, "f#", "F sharp");
    replace_all_ci_word(pre, ".net", "dot net");
    replace_all_ci_word(pre, ".cpp", " dot C P P");
    replace_all_ci_word(pre, ".hmb", " dot H M B");
    replace_all_ci_word(pre, ".gguf", " dot G G U F");
    replace_all_ci_word(pre, ".onnx", " dot onnx");
    replace_all_ci_word(pre, "t/s", "tokens per second");

    // Step 3: expand currency ($), version tags (v1.0.0), comma numbers, signed numbers, ordinals & units
    std::string out;
    out.reserve(pre.size() + 64);
    size_t i = 0;
    const size_t n = pre.size();
    auto ensure_leading_space = [&]() {
        if (!out.empty() && is_ascii_alpha(out.back())) out.push_back(' ');
    };
    auto ensure_trailing_space_if_alpha = [&]() {
        if (i < n && is_ascii_alpha(pre[i])) out.push_back(' ');
    };

    while (i < n) {
        // Currency ($50, $19.95, $82M, $5B, $100K)
        if (pre[i] == '$' && i + 1 < n && is_ascii_digit(pre[i + 1])) {
            ensure_leading_space();
            i++;
            size_t start = i;
            std::string digits;
            while (i < n && (is_ascii_digit(pre[i]) || (pre[i] == ',' && i + 3 < n && is_ascii_digit(pre[i + 1]) && is_ascii_digit(pre[i + 2]) && is_ascii_digit(pre[i + 3])))) {
                if (pre[i] != ',') digits.push_back(pre[i]);
                i++;
            }
            if (i + 1 < n && pre[i] == '.' && is_ascii_digit(pre[i + 1])) {
                size_t dot_pos = i;
                i++;
                size_t cs = i;
                while (i < n && is_ascii_digit(pre[i])) i++;
                // Check magnitude suffix right after decimal ($1.5M / $2.5B)
                if (i < n && (pre[i] == 'M' || pre[i] == 'm' || pre[i] == 'B' || pre[i] == 'b' || pre[i] == 'K' || pre[i] == 'k' || pre[i] == 'T' || pre[i] == 't') &&
                    (i + 1 == n || !is_ascii_alpha(pre[i + 1]))) {
                    char mag = static_cast<char>(std::tolower(static_cast<unsigned char>(pre[i])));
                    i++;
                    std::string scale = (mag == 'k') ? "thousand" : (mag == 'm' ? "million" : (mag == 'b' ? "billion" : "trillion"));
                    out += number_to_words(digits + "." + pre.substr(cs, i - 1 - cs)) + " " + scale + " dollars";
                    ensure_trailing_space_if_alpha();
                    continue;
                }
                int dollars = 0;
                try { dollars = std::stoi(digits); } catch (...) {}
                out += int_to_words(dollars) + (dollars == 1 ? " dollar" : " dollars");
                int cents = 0;
                try { cents = std::stoi(pre.substr(cs, std::min<size_t>(2, i - cs))); } catch (...) {}
                if (cents > 0) out += " and " + int_to_words(cents) + (cents == 1 ? " cent" : " cents");
                (void)dot_pos;
                ensure_trailing_space_if_alpha();
                continue;
            }
            if (i < n && (pre[i] == 'M' || pre[i] == 'm' || pre[i] == 'B' || pre[i] == 'b' || pre[i] == 'K' || pre[i] == 'k' || pre[i] == 'T' || pre[i] == 't') &&
                (i + 1 == n || !is_ascii_alpha(pre[i + 1]))) {
                char mag = static_cast<char>(std::tolower(static_cast<unsigned char>(pre[i])));
                i++;
                std::string scale = (mag == 'k') ? "thousand" : (mag == 'm' ? "million" : (mag == 'b' ? "billion" : "trillion"));
                int val = 0;
                try { val = std::stoi(digits); } catch (...) {}
                out += int_to_words(val) + " " + scale + " dollars";
                ensure_trailing_space_if_alpha();
                continue;
            }
            int dollars = 0;
            try { dollars = std::stoi(digits); } catch (...) {}
            out += int_to_words(dollars) + (dollars == 1 ? " dollar" : " dollars");
            (void)start;
            ensure_trailing_space_if_alpha();
            continue;
        }
        // Version tags like v1.0, v1.0.0, v2.1.4 (only when 'v'/'V' starts a word and precedes digit + '.' + digit)
        if ((pre[i] == 'v' || pre[i] == 'V') && (i == 0 || !is_ascii_alpha(pre[i - 1])) && i + 1 < n && is_ascii_digit(pre[i + 1])) {
            size_t p = i + 1;
            while (p < n && is_ascii_digit(pre[p])) p++;
            if (p + 1 < n && pre[p] == '.' && is_ascii_digit(pre[p + 1])) {
                ensure_leading_space();
                out += "version ";
                i++;
                bool first_seg = true;
                while (i < n && is_ascii_digit(pre[i])) {
                    if (!first_seg) out += " point ";
                    first_seg = false;
                    size_t seg_s = i;
                    while (i < n && is_ascii_digit(pre[i])) i++;
                    int seg_v = 0;
                    try { seg_v = std::stoi(pre.substr(seg_s, i - seg_s)); } catch (...) {}
                    out += int_to_words(seg_v);
                    if (i + 1 < n && pre[i] == '.' && is_ascii_digit(pre[i + 1])) {
                        i++;
                        continue;
                    }
                    break;
                }
                ensure_trailing_space_if_alpha();
                continue;
            }
        }
        // Signed negative numbers like -18 dB or -1.5 (NOT hyphenated identifiers like Kokoro-82M or GPT-4)
        if (pre[i] == '-' && i + 1 < n && is_ascii_digit(pre[i + 1]) &&
            (i == 0 || std::isspace(static_cast<unsigned char>(pre[i - 1])) || pre[i - 1] == '(' || pre[i - 1] == '=' || pre[i - 1] == ',')) {
            ensure_leading_space();
            out += "minus ";
            i++;
            continue;
        }
        if (pre[i] == '&') {
            out += " and ";
            i++;
            continue;
        }
        if (is_ascii_digit(pre[i])) {
            ensure_leading_space();
            std::string num_str;
            bool has_comma = false;
            while (i < n) {
                if (is_ascii_digit(pre[i])) {
                    num_str.push_back(pre[i]);
                    i++;
                } else if (pre[i] == ',' && i + 3 < n &&
                           is_ascii_digit(pre[i + 1]) && is_ascii_digit(pre[i + 2]) && is_ascii_digit(pre[i + 3]) &&
                           (i + 4 == n || !is_ascii_digit(pre[i + 4]))) {
                    has_comma = true;
                    i++;
                } else {
                    break;
                }
            }

            // Multi-part dotted version without 'v' (e.g. 1.0.0 or 2.1.4)
            if (!has_comma && i + 1 < n && pre[i] == '.' && is_ascii_digit(pre[i + 1])) {
                size_t scan = i + 1;
                while (scan < n && is_ascii_digit(pre[scan])) scan++;
                if (scan + 1 < n && pre[scan] == '.' && is_ascii_digit(pre[scan + 1])) {
                    int seg0 = 0;
                    try { seg0 = std::stoi(num_str); } catch (...) {}
                    out += int_to_words(seg0);
                    while (i + 1 < n && pre[i] == '.' && is_ascii_digit(pre[i + 1])) {
                        i++;
                        size_t seg_s = i;
                        while (i < n && is_ascii_digit(pre[i])) i++;
                        int seg_v = 0;
                        try { seg_v = std::stoi(pre.substr(seg_s, i - seg_s)); } catch (...) {}
                        out += " point " + int_to_words(seg_v);
                    }
                    ensure_trailing_space_if_alpha();
                    continue;
                }
                num_str.push_back('.');
                i++;
                while (i < n && is_ascii_digit(pre[i])) {
                    num_str.push_back(pre[i]);
                    i++;
                }
            }

            // Ordinals glued to integers: 1st, 2nd, 3rd, 4th, 21st, 30th...
            bool is_int = (num_str.find('.') == std::string::npos);
            if (is_int && i + 2 <= n) {
                std::string ord = to_lower_ascii(std::string_view(pre).substr(i, 2));
                bool right_ok = (i + 2 == n || !is_ascii_alpha(pre[i + 2]));
                if (right_ok && (ord == "st" || ord == "nd" || ord == "rd" || ord == "th")) {
                    int val = 0;
                    try { val = std::stoi(num_str); } catch (...) {}
                    if (val > 0) {
                        out += int_to_ordinal_words(val);
                        i += 2;
                        ensure_trailing_space_if_alpha();
                        continue;
                    }
                }
            }

            std::string spoken = number_to_words(num_str);

            // Check trailing unit (with optional single space)
            size_t u = i;
            while (u < n && pre[u] == ' ') u++;
            auto match_unit = [&](const char* unit_low, const char* expansion) -> bool {
                size_t ulen = std::char_traits<char>::length(unit_low);
                if (u + ulen <= n && to_lower_ascii(std::string_view(pre).substr(u, ulen)) == unit_low &&
                    (u + ulen == n || !is_ascii_alpha(pre[u + ulen]))) {
                    out += spoken + " " + expansion;
                    i = u + ulen;
                    ensure_trailing_space_if_alpha();
                    return true;
                }
                return false;
            };
            if (u < n && pre[u] == '%') { out += spoken + " percent"; i = u + 1; ensure_trailing_space_if_alpha(); continue; }
            if (match_unit("ghz", "gigahertz")) continue;
            if (match_unit("mhz", "megahertz")) continue;
            if (match_unit("khz", "kilohertz")) continue;
            if (match_unit("hz", "hertz")) continue;
            if (match_unit("dbfs", "D B F S")) continue;
            if (match_unit("lufs", "lufs")) continue;
            if (match_unit("db", "decibels")) continue;
            if (match_unit("bpm", "B P M")) continue;
            if (match_unit("gb", "gigabytes")) continue;
            if (match_unit("mb", "megabytes")) continue;
            if (match_unit("kb", "kilobytes")) continue;
            if (match_unit("tb", "terabytes")) continue;
            if (match_unit("ms", "milliseconds")) continue;

            out += spoken;
            // Always separate glued letter suffixes (e.g. 82M -> "eighty two M", 26B -> "twenty six B", 4K -> "four K", 24x -> "twenty four x")
            ensure_trailing_space_if_alpha();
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
    auto lookup_known = [&](const std::string& key, std::vector<std::string>& out) -> bool {
        if (auto it = lex.find(key); it != lex.end()) {
            out = it->second;
            return true;
        }
        return lookup_cmudict(key, out);
    };

    // 1. Curated sovereign/tech lexicon & natural unstressed English function words
    if (auto it = lex.find(lower); it != lex.end()) {
        return it->second;
    }

    // 2. Standalone single letters ('B', 'K', 'M', 'X', etc. — 'a' and 'i' already matched kLex above)
    if (lower.size() == 1 && is_ascii_alpha(lower[0])) {
        return spell_acronym(lower);
    }

    // 3. Auto-spell short ALL-CAPS consonant-only acronyms (e.g., HMB, GGUF, AVX, SSH, VPN, HTTP, RTX, PDF, PNG, DLL, EXE)
    if (word.size() >= 2 && word.size() <= 5) {
        bool all_upper = true;
        bool has_vowel = false;
        for (char c : word) {
            if (!is_ascii_upper(c)) { all_upper = false; break; }
            if (is_ascii_vowel_char(c)) has_vowel = true;
        }
        if (all_upper && !has_vowel) {
            return spell_acronym(word);
        }
    }

    // 4. Embedded 124,911-word CMU Pronouncing Dictionary (exact linguistic ARPAbet + stress digits)
    if (lookup_cmudict(lower, dst)) {
        return dst;
    }

    // 5. Morphological suffix resolution against BOTH kLex and CMUdict stems
    if (lower.size() > 2 && lower.ends_with("'s")) {
        if (lookup_known(lower.substr(0, lower.size() - 2), dst)) {
            append_plural_suffix(dst);
            return dst;
        }
    }
    if (lower.size() > 3 && lower.ends_with("ies")) {
        if (lookup_known(lower.substr(0, lower.size() - 3) + "y", dst)) {
            dst.push_back("Z");
            return dst;
        }
    }
    if (lower.size() > 3 && lower.ends_with("es")) {
        if (lookup_known(lower.substr(0, lower.size() - 2), dst) ||
            lookup_known(lower.substr(0, lower.size() - 1), dst)) {
            append_plural_suffix(dst);
            return dst;
        }
    }
    if (lower.size() > 2 && lower.ends_with("s") && !lower.ends_with("ss")) {
        if (lookup_known(lower.substr(0, lower.size() - 1), dst)) {
            append_plural_suffix(dst);
            return dst;
        }
    }
    if (lower.size() > 4 && lower.ends_with("ing")) {
        std::string stem = lower.substr(0, lower.size() - 3);
        if (lookup_known(stem, dst) || lookup_known(stem + "e", dst) ||
            (stem.size() >= 3 && stem[stem.size() - 1] == stem[stem.size() - 2] &&
             lookup_known(stem.substr(0, stem.size() - 1), dst))) {
            dst.push_back("IH0");
            dst.push_back("NG");
            return dst;
        }
    }
    if (lower.size() > 3 && lower.ends_with("ed")) {
        std::string stem = lower.substr(0, lower.size() - 2);
        if (lookup_known(stem, dst) || lookup_known(stem + "e", dst) ||
            (stem.size() >= 3 && stem[stem.size() - 1] == stem[stem.size() - 2] &&
             lookup_known(stem.substr(0, stem.size() - 1), dst))) {
            append_past_tense_suffix(dst);
            return dst;
        }
        if (lower.size() > 4 && lower.ends_with("ied")) {
            if (lookup_known(lower.substr(0, lower.size() - 3) + "y", dst)) {
                dst.push_back("D");
                return dst;
            }
        }
    }
    if (lower.size() > 4 && lower.ends_with("ly")) {
        std::string stem = lower.substr(0, lower.size() - 2);
        if (lookup_known(stem, dst)) {
            dst.push_back("L");
            dst.push_back("IY0");
            return dst;
        }
        if (lower.size() > 5 && lower.ends_with("ily") && lookup_known(lower.substr(0, lower.size() - 3) + "y", dst)) {
            dst.push_back("L");
            dst.push_back("IY0");
            return dst;
        }
    }
    if (lower.size() > 4 && lower.ends_with("er")) {
        std::string stem = lower.substr(0, lower.size() - 2);
        if (lookup_known(stem, dst) || lookup_known(stem + "e", dst)) {
            dst.push_back("ER0");
            return dst;
        }
    }
    if (lower.size() > 5 && lower.ends_with("ness")) {
        if (lookup_known(lower.substr(0, lower.size() - 4), dst)) {
            dst.insert(dst.end(), {"N", "AH0", "S"});
            return dst;
        }
    }
    if (lower.size() > 5 && lower.ends_with("ful")) {
        if (lookup_known(lower.substr(0, lower.size() - 3), dst)) {
            dst.insert(dst.end(), {"F", "AH0", "L"});
            return dst;
        }
    }
    if (lower.size() > 5 && lower.ends_with("less")) {
        if (lookup_known(lower.substr(0, lower.size() - 4), dst)) {
            dst.insert(dst.end(), {"L", "AH0", "S"});
            return dst;
        }
    }

    // Rule-based clean-room English G2P fallback
    std::string w;
    w.reserve(lower.size());
    for (char c : lower) if (c != '\'') w.push_back(c);

    bool strip_ed = w.size() > 4 && w.ends_with("ed") && !w.ends_with("eed");
    bool strip_s = !strip_ed && w.size() > 3 && w.ends_with("s") && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is");
    std::string core = strip_ed ? w.substr(0, w.size() - 2) : (strip_s ? w.substr(0, w.size() - 1) : w);

    size_t idx = 0;
    const size_t len = core.size();
    while (idx < len) {
        // 6-char & 5-char English morphological patterns
        if (idx + 6 <= len) {
            std::string_view sub(core.data() + idx, 6);
            if (sub == "eation") {
                dst.insert(dst.end(), {"IY0", "EY1", "SH", "AH0", "N"});
                idx += 6;
                continue;
            }
        }
        if (idx + 5 <= len) {
            std::string_view sub(core.data() + idx, 5);
            if (sub == "ation") {
                dst.insert(dst.end(), {"EY1", "SH", "AH0", "N"});
                idx += 5;
                continue;
            }
            if (sub == "otion") {
                dst.insert(dst.end(), {"OW1", "SH", "AH0", "N"});
                idx += 5;
                continue;
            }
            if (sub == "ution") {
                dst.insert(dst.end(), {"UW1", "SH", "AH0", "N"});
                idx += 5;
                continue;
            }
            if (sub == "ition") {
                dst.insert(dst.end(), {"IH1", "SH", "AH0", "N"});
                idx += 5;
                continue;
            }
        }
        // 4-char patterns
        if (idx + 4 <= len) {
            std::string_view sub(core.data() + idx, 4);
            if (sub == "tion" || sub == "sion") {
                dst.push_back(core[idx] == 't' ? "SH" : "ZH");
                dst.push_back("AH0");
                dst.push_back("N");
                idx += 4;
                continue;
            }
            if (sub == "ture" && idx + 4 == len) {
                dst.insert(dst.end(), {"CH", "ER0"});
                idx += 4;
                continue;
            }
            if (sub == "sure" && idx + 4 == len) {
                dst.insert(dst.end(), {"ZH", "ER0"});
                idx += 4;
                continue;
            }
            if ((sub == "able" || sub == "ible") && idx + 4 == len) {
                dst.insert(dst.end(), {"AH0", "B", "AH0", "L"});
                idx += 4;
                continue;
            }
            if ((sub == "ious" || sub == "eous") && idx + 4 == len) {
                dst.insert(dst.end(), {"IY0", "AH0", "S"});
                idx += 4;
                continue;
            }
            if (sub == "less" && idx + 4 == len) {
                dst.insert(dst.end(), {"L", "AH0", "S"});
                idx += 4;
                continue;
            }
            if (sub == "ness" && idx + 4 == len) {
                dst.insert(dst.end(), {"N", "AH0", "S"});
                idx += 4;
                continue;
            }
            if (sub == "ment" && idx + 4 == len) {
                dst.insert(dst.end(), {"M", "AH0", "N", "T"});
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
        // 3-char patterns
        if (idx + 3 <= len) {
            std::string_view sub(core.data() + idx, 3);
            if (sub == "igh") { dst.push_back("AY"); idx += 3; continue; }
            if (sub == "tch") { push_dedup_consonant(dst, "CH"); idx += 3; continue; }
            if (sub == "dge") { push_dedup_consonant(dst, "JH"); idx += 3; continue; }
            if (sub == "are" && idx + 3 == len) { dst.push_back("EH"); dst.push_back("R"); idx += 3; continue; }
            if (sub == "ire" && idx + 3 == len) { dst.push_back("AY"); dst.push_back("ER0"); idx += 3; continue; }
            if (sub == "ore" && idx + 3 == len) { dst.push_back("AO"); dst.push_back("R"); idx += 3; continue; }
            if (sub == "ure" && idx + 3 == len) { dst.push_back("UH"); dst.push_back("R"); idx += 3; continue; }
            if (sub == "all" && (idx + 3 == len || !is_ascii_vowel_char(core[idx + 3]))) {
                dst.push_back("AO"); push_dedup_consonant(dst, "L"); idx += 3; continue;
            }
            if (sub == "alk") { dst.push_back("AO"); push_dedup_consonant(dst, "K"); idx += 3; continue; }
            if (sub == "ous" && idx + 3 == len) { dst.push_back("AH0"); dst.push_back("S"); idx += 3; continue; }
            if (sub == "ful" && idx + 3 == len) { dst.push_back("F"); dst.push_back("AH0"); dst.push_back("L"); idx += 3; continue; }
            if (sub == "qua") {
                dst.push_back("K"); dst.push_back("W"); dst.push_back("AA");
                idx += 3;
                continue;
            }
        }
        // Syllabic final -le after consonant (simple, single, purple, gentle, little, candle, table)
        if (idx + 2 == len && core[idx] == 'l' && core[idx + 1] == 'e' && idx > 0 && !is_ascii_vowel_char(core[idx - 1])) {
            dst.push_back("AH0");
            push_dedup_consonant(dst, "L");
            idx += 2;
            continue;
        }
        // 2-char digraphs
        if (idx + 2 <= len) {
            std::string_view di(core.data() + idx, 2);
            bool matched = true;
            if (di == "sh") push_dedup_consonant(dst, "SH");
            else if (di == "ch") push_dedup_consonant(dst, "CH");
            else if (di == "th") push_dedup_consonant(dst, "TH");
            else if (di == "ph") push_dedup_consonant(dst, "F");
            else if (di == "gh") { if (idx == 0) push_dedup_consonant(dst, "G"); }
            else if (di == "ng") {
                push_dedup_consonant(dst, "NG");
                // ng before syllabic -le (single, tangle, mingle, angle) keeps hard G
                if (idx + 4 == len && core[idx + 2] == 'l' && core[idx + 3] == 'e') {
                    dst.push_back("G");
                }
            }
            else if (di == "qu") { push_dedup_consonant(dst, "K"); dst.push_back("W"); }
            else if (di == "kn" && idx == 0) push_dedup_consonant(dst, "N");
            else if (di == "wr" && idx == 0) push_dedup_consonant(dst, "R");
            else if (di == "wh") push_dedup_consonant(dst, "W");
            else if (di == "oo") dst.push_back("UW");
            else if (di == "ee" || di == "ea") dst.push_back("IY");
            else if (di == "ey" && idx + 2 == len) dst.push_back("IY0");
            else if (di == "ai" || di == "ay") dst.push_back("EY");
            else if (di == "oa" || di == "ow") dst.push_back("OW");
            else if (di == "ou") dst.push_back("AW");
            else if (di == "oi" || di == "oy") dst.push_back("OY");
            else if (di == "au" || di == "aw") dst.push_back("AO");
            else if (di == "ar") { dst.push_back("AA"); dst.push_back("R"); }
            else if (di == "er" || di == "ir" || di == "ur") dst.push_back("ER");
            else if (di == "or") { dst.push_back("AO"); dst.push_back("R"); }
            else if (di == "ck") push_dedup_consonant(dst, "K");
            else matched = false;

            if (matched) {
                idx += 2;
                continue;
            }
        }

        // Silent final 'e' (unless very short open syllable like "be", "he", "me")
        if (idx == len - 1 && core[idx] == 'e' && len > 2) {
            idx++;
            continue;
        }

        bool magic_e = (idx + 2 == len - 1) && (core.back() == 'e') &&
                       core[idx + 1] != 'a' && core[idx + 1] != 'e' && core[idx + 1] != 'i' &&
                       core[idx + 1] != 'o' && core[idx + 1] != 'u' && core[idx + 1] != 'w' &&
                       core[idx + 1] != 'y' && core[idx + 1] != 'r';
        bool open_final_vowel = (idx == len - 1 && len <= 3);

        char ch = core[idx];
        switch (ch) {
            case 'a': {
                bool after_w = (idx > 0 && core[idx - 1] == 'w' && idx + 1 < len && core[idx + 1] != 'k' && core[idx + 1] != 'g' && core[idx + 1] != 'x');
                dst.push_back(magic_e ? "EY" : (after_w ? "AA" : "AE"));
                break;
            }
            case 'b': push_dedup_consonant(dst, "B"); break;
            case 'c': push_dedup_consonant(dst, (idx + 1 < len && (core[idx + 1] == 'e' || core[idx + 1] == 'i' || core[idx + 1] == 'y')) ? "S" : "K"); break;
            case 'd': push_dedup_consonant(dst, "D"); break;
            case 'e': dst.push_back((magic_e || open_final_vowel) ? "IY" : "EH"); break;
            case 'f': push_dedup_consonant(dst, "F"); break;
            case 'g': push_dedup_consonant(dst, (idx + 1 < len && (core[idx + 1] == 'e' || core[idx + 1] == 'i' || core[idx + 1] == 'y')) ? "JH" : "G"); break;
            case 'h': push_dedup_consonant(dst, "HH"); break;
            case 'i': dst.push_back(magic_e ? "AY" : "IH"); break;
            case 'j': push_dedup_consonant(dst, "JH"); break;
            case 'k': push_dedup_consonant(dst, "K"); break;
            case 'l': push_dedup_consonant(dst, "L"); break;
            case 'm': push_dedup_consonant(dst, "M"); break;
            case 'n': push_dedup_consonant(dst, "N"); break;
            case 'o': dst.push_back((magic_e || open_final_vowel || idx == len - 1) ? "OW" : "AA"); break;
            case 'p': push_dedup_consonant(dst, "P"); break;
            case 'q': push_dedup_consonant(dst, "K"); break;
            case 'r': push_dedup_consonant(dst, "R"); break;
            case 's': push_dedup_consonant(dst, "S"); break;
            case 't': push_dedup_consonant(dst, "T"); break;
            case 'u': dst.push_back(magic_e ? "UW" : "AH"); break;
            case 'v': push_dedup_consonant(dst, "V"); break;
            case 'w': push_dedup_consonant(dst, "W"); break;
            case 'x': push_dedup_consonant(dst, "K"); dst.push_back("S"); break;
            case 'y': dst.push_back(idx == 0 ? "Y" : (len <= 3 ? "AY" : "IY0")); break;
            case 'z': push_dedup_consonant(dst, "Z"); break;
            default: break;
        }
        idx++;
    }

    if (strip_ed) append_past_tense_suffix(dst);
    if (strip_s) append_plural_suffix(dst);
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
        unsigned char uc = static_cast<unsigned char>(normalized[i]);
        char c = normalized[i];

        // Preserve Kokoro native UTF-8 ellipsis '…' (\xE2\x80\xA6)
        if (uc == 0xE2 && i + 2 < n &&
            static_cast<unsigned char>(normalized[i + 1]) == 0x80 &&
            static_cast<unsigned char>(normalized[i + 2]) == 0xA6) {
            if (!ipa.empty() && ipa.back() == ' ') ipa.pop_back();
            ipa += "\xE2\x80\xA6 ";
            i += 3;
            continue;
        }
        if (std::isspace(uc) || c == '-' || c == '/' || c == '_') {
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

            // Detect whether phones already carry explicit ARPAbet stress digits (0/1/2)
            bool has_explicit_stress = false;
            std::vector<size_t> vowel_indices;
            for (size_t k = 0; k < phones.size(); ++k) {
                int st = -1;
                std::string base = strip_stress(phones[k], st);
                if (st >= 0) has_explicit_stress = true;
                if (vowels.count(base) > 0) vowel_indices.push_back(k);
            }

            // Pick heuristic primary stress index only when lexicon did not provide explicit digits
            size_t auto_stress_idx = std::string::npos;
            if (!has_explicit_stress && !vowel_indices.empty() &&
                unstressed.find(lower_w) == unstressed.end() && phones.size() > 1) {
                if (vowel_indices.size() >= 2 && has_penultimate_stress_suffix(lower_w)) {
                    auto_stress_idx = vowel_indices[vowel_indices.size() - 2];
                } else if (vowel_indices.size() >= 2 && has_unstressed_prefix(lower_w)) {
                    auto_stress_idx = vowel_indices[1];
                } else {
                    auto_stress_idx = vowel_indices[0];
                }
            }

            for (size_t k = 0; k < phones.size(); ++k) {
                int st = -1;
                std::string base = strip_stress(phones[k], st);
                auto it = arpa_to_ipa.find(base);
                if (it == arpa_to_ipa.end()) continue;

                bool is_primary = (st == 1) || (!has_explicit_stress && k == auto_stress_idx);
                bool is_secondary = (st == 2);

                std::string sym = it->second;
                if (base == "AH" && (is_primary || is_secondary)) {
                    sym = "\xCA\x8C"; // ʌ (stressed strut vowel)
                }
                if (is_primary) {
                    ipa += "\xCB\x88"; // ˈ primary stress
                } else if (is_secondary) {
                    ipa += "\xCB\x8C"; // ˌ secondary stress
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
