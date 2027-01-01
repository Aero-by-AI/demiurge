#pragma once
// Routed Q8 matrices stay pinned in CardStore while the HIP module multiplies them.
inline bool g_residentEnabled=[](){const char* v=std::getenv("CARD_EXPERTS");return v && std::string(v)=="1";}();
inline uint64_t g_residentMatrices = 0;
inline bool ResidentProducts(const std::vector<CardAddress>& matrices, unsigned rows,
                             const FewInputs& in, unsigned fanout, std::vector<float>& out)
{
    if (in.cols>4096 || in.cols%32 || matrices.empty() || matrices.size()>65535 ||
        matrices.size()!=size_t(in.count)*fanout ||
        std::any_of(in.strict.begin(),in.strict.end(),[](auto x){return x!=0;}))
        return false;
    const size_t blocks=in.cols/32;
    std::vector<double> scales(size_t(in.count)*blocks);
    for(unsigned t=0;t<in.count;++t)
        for(size_t b=0;b<blocks;++b)
            scales[t*blocks+b]=in.scales[t*blocks+GetScaleSlot(b,blocks)];
    out.resize(matrices.size()*rows);
    if(g_residentRows(matrices.data(),matrices.size(),rows,in.cols,fanout,
                      GetDigits(in,0),scales.data(),out.data())) return false;
    g_residentMatrices += matrices.size();
    return true;
}

inline bool RunResidentExperts(const LayerWeights& layer, uint32_t layerIndex, uint32_t used,
                                const std::vector<uint32_t>& chosen, const FewInputs& input,
                                std::vector<float>& parts)
{
    
    if(!g_residentEnabled || !g_residentRows || !GetCardStore().open || chosen.empty() || chosen.size()>32767 ||
       layer.expertGate.type!=TYPE_Q8_0 || layer.expertUp.type!=TYPE_Q8_0 || layer.expertDown.type!=TYPE_Q8_0 ||
       layer.expertGate.rows!=layer.expertUp.rows || layer.expertGate.cols!=input.cols ||
       layer.expertUp.cols!=input.cols || layer.expertDown.cols!=layer.expertGate.rows ||
       !EnterCard()) return false;
    ExpertCache& cache=GetExpertCache();
    CardStore& card=GetCardStore();
    // One pin per slot occurrence, even if different prompt tokens chose the same expert.
    struct Pins {
        ExpertCache& cache; CardStore& card; std::vector<int32_t> slots;
        ~Pins(){std::lock_guard<std::mutex> guard(cache.lock);for(auto s:slots)EndCardLoad(card,s);}
    } pins{cache,card,{}};
    std::vector<CardAddress> gates,downs;
    pins.slots.reserve(chosen.size()); gates.reserve(chosen.size()*2); downs.reserve(chosen.size());
    {
        std::lock_guard<std::mutex> guard(cache.lock);
        for(auto e:chosen){
            int slot=BeginCardRead(card,layerIndex*cache.experts+e);
            if(slot<0) return false;
            pins.slots.push_back(slot);
            gates.push_back(GetCardPiece(card,slot,0));gates.push_back(GetCardPiece(card,slot,1));
            downs.push_back(GetCardPiece(card,slot,2));
        }
    }
    unsigned width=layer.expertGate.rows;
    std::vector<float> gateUp;
    if(!ResidentProducts(gates,width,input,2*used,gateUp)) return false;
    FewInputs gated;
    SetInputs(gated,chosen.size(),width); ReserveDigits(gated);
    for(unsigned i=0;i<chosen.size();++i){
        float* x=GetInput(gated,i);
        const float* gate=gateUp.data()+size_t(i)*2*width;
        for(unsigned j=0;j<width;++j)x[j]=GetSilu(gate[j])*gate[width+j];
        QuantizeColumn(gated,i);
    }
    return ResidentProducts(downs,layer.expertDown.rows,gated,1,parts);
}
