// include/basalt/core/expert_tier_lab_own.inc - the lab switches' part of ExpertTier's own members (included inside the class, expert_tier.hpp; their order counts: later_reads_ ends before later_).
    using Later = LabLater; using Wish = LabWish;   ///< lab: a read behind the decode or ahead of a layer, an expert left out
    std::vector<std::unique_ptr<Later>> later_; std::unique_ptr<core::LabQueueReads> later_reads_;   // after later_: it ends first
    bool take_back(Later& b); int who() const { return s_.profile_layer_lo > 0 ? 2 : 1; }   ///< this store's bit in the flags that the two cards' stores share (LabQueueReads::blocking, needed)
    int64_t victim_ = -1;                   ///< take_place: the expert that left (-1: the place was empty)
    std::vector<int32_t> given_back_;       ///< places that nothing took, for any layer (LAB_POOL)
    int64_t asked_[2] = {}, stayed_ = 0;    ///< reads ahead: sure ones, patient ones; experts that kept their place because the layer went by without the new one
    int64_t rest_at_ = -1, rest_ = 0;       ///< lab: LAB_PLACES_REST: with rest_at_ slots a layer, so many more in all: what is left where one more in every layer does not fit
    void fit_rest(int64_t per_layer, uint64_t free_b, uint64_t room_reserve, uint64_t floor_b);
    /// lab: LAB_POOL=1: the layers share the RAM places, so that a layer with more need holds more experts; the one that was used longest ago in any layer leaves. A place is then `span_` * the layer whose span holds it + its slot there (0: each layer has its own).
    int32_t span_ = 0; void pool_open();
    /// lab: LAB_LAND=1: a RAM place is whole pages, so that the pages an expert begins and ends in may land around it as well: the drive writes all of it there itself. Without it the first and the last piece of every read are copied out of a buffer (and every piece of a read ahead).
    bool whole_pages_ = false;
    /// From one RAM place of a layer without size classes to the next: its largest expert and the slack (core::policy::place_slack).
    uint64_t ram_stride(int layer) const {
        const uint64_t b = s_.layers[(size_t) layer].blob_bytes, slack = core::policy::place_slack(homes_);
        return (whole_pages_ ? (b + slack - 1) / slack * slack : b) + slack;
    }
    /// A RAM place for an expert of `layer`: a vacant one or its victim's, never one of `busy` or the source of a copy on its way; -1: none.
    /// `busy_layer`: the layer `busy` are experts of (-1: `layer`).
    int32_t take_place(int layer, const int32_t* busy, int n_busy, int busy_layer = -1);
    /// lab: LAB_HOT=N: up to N experts the routing wanted and the lossy rule left out wait in a list; whenever a background read is free, the one used most of late (a count that halves every 128 tokens) is read next, whatever its layer.
    static int lab_hot(); std::vector<Wish> wishes_;
    std::vector<uint8_t> wished_;            ///< [layer * n_expert + e] in wishes_
    std::vector<float> hot_;                 ///< [layer * n_expert + e] uses, as of token hot_at_
    std::vector<uint64_t> hot_at_, sq_at_;   ///< the token at which hot_ and sq_ stand
    float hot_now(size_t id) const { return hot_[id] * std::exp2(-(float) (token_ - hot_at_[id]) / 128.0f); }
    const float* parts_ = nullptr;   ///< lab: set_parts
    void wish_back(int layer, int e); int64_t wished_back_ = 0;   ///< lab: LAB_BACK
    void warm(size_t id, float by) { hot_[id] = hot_now(id) + by, hot_at_[id] = token_; }
    void learn_hot(int layer, const int32_t* wants, int n, const int32_t* ids, int k);
    /// lab: LAB_RULE. 1: which expert leaves RAM and which wish is read first go by the squares of the weights it was chosen with in the last 32, 128 and 512 tokens (by its place among the choices, whose squares are known on average). 2: by its uses. Either needs the counts that LAB_HOT keeps. Both: an expert moves to a card only when it was used four times as often of late as the one that has to leave there, the least used of the layer.
    std::vector<std::array<float, 4>> sq_;   ///< [layer * n_expert + e] the squares, as of token sq_at_; the fourth ones only of replies (LAB_RULE_SLOW)
    static float old(int half, uint64_t tokens);   ///< what a count is worth after `tokens`: half: 0, 1, 2 for a half-life of 32, 128, 512
    float worth(size_t id) const;
    bool earns_card(int layer, int e) const;
public:
    static int lab_rule();
    /// A window's choices [n_tokens][k], the heaviest first, whether they were computed or not (-1: not known). `reach`: how likely each row counts.
    void note_choices(int layer, const int32_t* ids, int n_tokens, int k, const float* reach);
private:
    uint32_t care_rows_ = 0; float care_fast_ = -1.0f, care_slow_ = -1.0f;
    int64_t learned_ = 0, unlearned_ = 0, early_reads_ = 0, early_used_ = 0, early_met_ = 0;   ///< lab: counts for the report
    Later* early_[kMaxK] = {}; int n_early_ = 0, early_by_[2] = {};   ///< [read of the last lookup] the early read it waits for (their entries are the last ones)
    std::vector<uint8_t> named_;             ///< [layer * n_expert + e] read early and not asked for yet
    struct { long n = 0, experts = 0; double ms = 0; } wait_[3];   ///< lab: waits for the drive: for an expert nobody had named, for one a learned map had named (late), for one a look ahead had named
    bool wait_open_ = false;       ///< lab: the wait at work has its entry already
    std::vector<float> wait_by_;   ///< lab: [layer * 2 + (0: nobody had named it, 1: somebody had)] ms
    void lab_close();                       ///< the destructor's part for all of the lab's
    std::vector<float> heat_;               ///< lab: [layer * n_expert + e]
    std::vector<float> told_; std::vector<uint64_t> told_at_;   ///< lab: LAB_REPLY_HEAT: [layer * n_expert + e] uses in replies, as of the token told_at_[layer]
    int64_t heated_ = 0, heated_card_ = 0; bool open_later(std::string& err); void later_land(bool wait); bool lands_late() const;   ///< lab: LAB_LAZY
    void land_arrived(int layer); std::vector<uint8_t> arrived_;   ///< lab: ... the copies that are there take their places
    bool on_its_way(int layer, int e) const;   ///< lab: a copy of the expert to the card is queued or running
