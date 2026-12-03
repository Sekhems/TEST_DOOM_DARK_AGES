// spv_probe.h - tools to find WHY a driver rejects a huge shader: function listing and function stubbing.
// Included INSIDE namespace spvrw (needs ForEachId). No OS dependencies.
struct ProbeFn { uint32_t id = 0; size_t b = 0, e = 0; uint32_t words = 0, insts = 0, loops = 0, images = 0, subgroup = 0, atomics = 0, calls = 0; bool entry = false; };

inline bool ProbeParse(const uint32_t* in, size_t n, std::vector<RqInst>& v, std::string& err) { return RqParse(in, n, v, err); }

inline bool ProbeListFunctions(const std::vector<RqInst>& T, std::vector<ProbeFn>& out) {
    std::unordered_set<uint32_t> entries;
    for (auto& I : T) if (I.op == 15 && I.w.size() >= 3) entries.insert(I.w[2]);
    for (size_t i = 0; i < T.size(); ++i) {
        if (T[i].op != 54) continue;
        ProbeFn f; f.id = T[i].w[2]; f.b = i; size_t e = i;
        while (e < T.size() && T[e].op != 56) ++e;
        if (e >= T.size()) return false;
        f.e = e; f.entry = entries.count(f.id) != 0;
        for (size_t k = i; k <= e; ++k) {
            const RqInst& I = T[k]; f.words += (uint32_t)I.w.size(); ++f.insts;
            if (I.op == 246) ++f.loops;
            else if (I.op == 57) ++f.calls;
            else if ((I.op >= 87 && I.op <= 100) || I.op == 5 + 0 * 1) { if (I.op >= 87) ++f.images; }
            else if (I.op >= 333 && I.op <= 366) ++f.subgroup;
            else if (I.op >= 227 && I.op <= 242) ++f.atomics;
        }
        out.push_back(f); i = e;
    }
    return true;
}

// Replaces the bodies of the functions in `stub` by "return null". Entry-point functions are never stubbed.
inline bool ProbeStub(const uint32_t* hdr, const std::vector<RqInst>& T, uint32_t bound, const std::vector<ProbeFn>& fns,
                      const std::unordered_set<uint32_t>& stub, std::vector<uint32_t>& out, std::string& err) {
    uint32_t voidT = 0; for (auto& I : T) if (I.op == 19) { voidT = I.w[1]; break; }
    std::unordered_map<uint32_t, ProbeFn> byId; for (auto& f : fns) byId[f.id] = f;
    std::unordered_set<uint32_t> removed;                       // result ids defined inside stubbed bodies
    for (auto& f : fns) if (stub.count(f.id) && !f.entry) {
        for (size_t k = f.b + 1; k < f.e; ++k) {
            const RqInst& I = T[k]; if (I.op == 55) continue;    // keep parameters
            ForEachId(I.w.data(), I.op, (uint32_t)I.w.size(), [&](size_t p, char r) { if (r == 'R') removed.insert(I.w[p]); });
        }
    }
    std::unordered_map<uint32_t, uint32_t> nullOf;              // return type -> OpConstantNull id
    std::vector<RqInst> newConsts;
    auto retNull = [&](uint32_t t) { auto it = nullOf.find(t); if (it != nullOf.end()) return it->second; uint32_t id = bound++; nullOf[t] = id; newConsts.push_back(RqMake(46, { t, id })); return id; };
    std::vector<RqInst> body; body.reserve(T.size());
    size_t firstFn = T.size(); for (size_t i = 0; i < T.size(); ++i) if (T[i].op == 54) { firstFn = i; break; }
    for (size_t i = 0; i < T.size(); ++i) {
        const RqInst& I = T[i];
        if (i < firstFn && (I.op == 5 || I.op == 6 || I.op == 71 || I.op == 72) && removed.count(I.w[1])) continue;
        if (I.op == 54) {
            auto it = byId.find(I.w[2]);
            if (it != byId.end() && stub.count(I.w[2]) && !it->second.entry) {
                const ProbeFn& f = it->second;
                body.push_back(I);
                size_t k = f.b + 1; while (k < f.e && T[k].op == 55) body.push_back(T[k++]);
                body.push_back(RqMake(248, { bound++ }));
                if (I.w[1] == voidT) body.push_back(RqMake(253, {}));
                else body.push_back(RqMake(254, { retNull(I.w[1]) }));
                body.push_back(T[f.e]);
                i = f.e; continue;
            }
        }
        body.push_back(I);
    }
    out.assign(hdr, hdr + 5);
    size_t ins = body.size(); for (size_t i = 0; i < body.size(); ++i) if (body[i].op == 54) { ins = i; break; }
    for (size_t i = 0; i < ins; ++i) out.insert(out.end(), body[i].w.begin(), body[i].w.end());
    for (auto& c : newConsts) out.insert(out.end(), c.w.begin(), c.w.end());
    for (size_t i = ins; i < body.size(); ++i) out.insert(out.end(), body[i].w.begin(), body[i].w.end());
    out[3] = bound;
    return true;
}

// ---- ablations: replace whole classes of instructions by trivial equivalents (compile-only experiments) --------------
enum { AB_SUBGROUP = 1, AB_ATOMIC = 2, AB_IMGWRITE = 4, AB_AMDEXT = 8, AB_IMGSAMPLE = 16 };
inline const char* ProbeAblationName(uint32_t m) {
    switch (m) { case AB_SUBGROUP: return "subgroup ops"; case AB_ATOMIC: return "atomics"; case AB_IMGWRITE: return "image writes";
                 case AB_AMDEXT: return "SPV_AMD_* ext insts"; case AB_IMGSAMPLE: return "image sample/fetch/read"; default: return "combined"; }
}
inline bool ProbeAblate(const uint32_t* hdr, const std::vector<RqInst>& T, uint32_t bound, uint32_t mask, std::vector<uint32_t>& out, uint32_t& changed) {
    std::unordered_set<uint32_t> amd;
    for (auto& I : T) if (I.op == 11 && RqStr(I.w, 2).compare(0, 7, "SPV_AMD") == 0) amd.insert(I.w[1]);
    std::unordered_map<uint32_t, uint32_t> nullOf; std::vector<RqInst> consts;
    auto nul = [&](uint32_t t) { auto it = nullOf.find(t); if (it != nullOf.end()) return it->second; uint32_t id = bound++; nullOf[t] = id; consts.push_back(RqMake(46, { t, id })); return id; };
    std::vector<RqInst> body; changed = 0;
    for (auto& I : T) {
        bool hasRes = false; uint32_t cls = 0;
        if ((mask & AB_SUBGROUP) && I.op >= 333 && I.op <= 366) { cls = AB_SUBGROUP; hasRes = true; }
        else if ((mask & AB_ATOMIC) && I.op >= 227 && I.op <= 242) { cls = AB_ATOMIC; hasRes = (I.op != 228); }
        else if ((mask & AB_IMGWRITE) && I.op == 99) { cls = AB_IMGWRITE; hasRes = false; }
        else if ((mask & AB_AMDEXT) && I.op == 12 && I.w.size() > 4 && amd.count(I.w[3])) { cls = AB_AMDEXT; hasRes = true; }
        else if ((mask & AB_IMGSAMPLE) && I.op >= 87 && I.op <= 98) { cls = AB_IMGSAMPLE; hasRes = true; }
        if (!cls) { body.push_back(I); continue; }
        ++changed;
        if (!hasRes) continue;                                   // delete the instruction
        body.push_back(RqMake(83, { I.w[1], I.w[2], nul(I.w[1]) }));   // %R = OpCopyObject %T %null
    }
    out.assign(hdr, hdr + 5);
    size_t ins = body.size(); for (size_t i = 0; i < body.size(); ++i) if (body[i].op == 54) { ins = i; break; }
    for (size_t i = 0; i < ins; ++i) out.insert(out.end(), body[i].w.begin(), body[i].w.end());
    for (auto& c : consts) out.insert(out.end(), c.w.begin(), c.w.end());
    for (size_t i = ins; i < body.size(); ++i) out.insert(out.end(), body[i].w.begin(), body[i].w.end());
    out[3] = bound;
    return true;
}
