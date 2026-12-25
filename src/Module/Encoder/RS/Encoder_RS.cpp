/*
 * The SIMD Reed-Solomon kernels are adapted from
 * https://github.com/sudo-LuSer/FFT_in_Finite_Fields_Reed_Solomon_Error_Correction.
 * Copyright (c) 2026 Nasr-allah. See LICENSES/RS-implementation-MIT.txt.
 */

#include <algorithm>
#include <climits>
#include <numeric>
#include <sstream>
#include <streampu.hpp>
#include <string>
#include <type_traits>

#include <mipp.h>

#include "Module/Encoder/RS/Encoder_RS.hpp"

using namespace aff3ct;
using namespace aff3ct::module;

namespace
{
template<typename S>
inline int rs_symbol_to_int(const S value, const int field_mask)
{
    using U = typename std::make_unsigned<S>::type;
    return static_cast<int>(static_cast<U>(value) & static_cast<U>(field_mask));
}
}

template<typename B>
Encoder_RS<B>::Encoder_RS(const int& K, const int& N, const tools::RS_polynomial_generator& GF)
  : Encoder<B>(K * GF.get_m(), N * GF.get_m())
  , K_rs(K)
  , N_rs(N)
  , m(GF.get_m())
  , n_rdncy_bits(GF.get_n_rdncy() * m)
  , n_rdncy(GF.get_n_rdncy())
  , alpha_to(GF.get_alpha_to())
  , index_of(GF.get_index_of())
  , g(GF.get_g())
  , mt(GF.get_mt())
  , bb(n_rdncy)
  , packed_U_K(K_rs)
  , packed_X_N(N_rs)
{
    const std::string name = "Encoder_RS";
    this->set_name(name);
    for (auto& t : this->tasks)
        t->set_replicability(true);

    if ((this->N_rs - this->K_rs) != n_rdncy)
    {
        std::stringstream message;
        message << "'N_rs - K_rs' is different than 'n_rdncy' ('K_rs' = " << K_rs << ", 'N_rs' = " << N_rs
                << ", 'n_rdncy' = " << n_rdncy << ", 'N_rs - K_rs' = " << (this->N_rs - this->K_rs) << ").";
        throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
    }

    if ((int)sizeof(S) * CHAR_BIT < GF.get_m())
    {
        std::stringstream message;
        message << "The given Galois Field is too big to be stored in a 'S' type ('S' = " << typeid(S).name()
                << ", 'GF.get_m()' = " << GF.get_m() << ").";
        throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
    }

    std::iota(
      this->info_bits_pos.begin(), this->info_bits_pos.end(), n_rdncy); // redundancy on the first 'n_rdncy' bits
}

template<typename B>
Encoder_RS<B>*
Encoder_RS<B>::clone() const
{
    auto m = new Encoder_RS(*this);
    m->deep_copy(*this);
    return m;
}

template<typename B>
void
Encoder_RS<B>::__encode(const S* U_K, int* parity)
{
    std::fill(parity, parity + this->n_rdncy, 0);

    const int field_mask = (1 << this->m) - 1;
    const int* const mt = this->mt.data();
    constexpr int lanes = mipp::N<int>();

    // The feedback recurrence is sequential over message symbols. For each
    // feedback value, however, the parity taps are independent and can be
    // updated in parallel. Process high indices first to preserve the old
    // par[j - 1] values required by the recurrence.
    for (auto i = this->K_rs - 1; i >= 0; --i)
    {
        const int feedback = rs_symbol_to_int(U_K[i], field_mask) ^ parity[this->n_rdncy - 1];
        const int* const products = mt + static_cast<size_t>(feedback) * this->n_rdncy;

        int end = this->n_rdncy;
        while (end - 1 >= lanes)
        {
            const int start = end - lanes;
            mipp::Reg<int> previous;
            mipp::Reg<int> generator_product;
            previous.load(parity + start - 1);
            generator_product.load(products + start);
            (previous ^ generator_product).store(parity + start);
            end = start;
        }

        for (auto j = end - 1; j > 0; --j)
            parity[j] = parity[j - 1] ^ products[j];

        parity[0] = products[0];
    }
}

template<typename B>
void
Encoder_RS<B>::_encode(const B* U_K, B* X_N, const size_t /*frame_id*/)
{
    spu::tools::Bit_packer::pack(U_K, this->packed_U_K.data(), this->K, 1, false, this->m);

    // Generate the parity symbols (MIPP-vectorized over the parity taps).
    this->__encode(this->packed_U_K.data(), this->bb.data());

    spu::tools::Bit_packer::unpack(this->bb.data(), X_N, this->n_rdncy_bits, 1, false, this->m);

    // Copy the systematic bits at the end of the codeword.
    std::copy(U_K, U_K + this->K, X_N + this->n_rdncy_bits);
}

template<typename B>
bool
Encoder_RS<B>::is_codeword(const B* X_N)
{
    spu::tools::Bit_packer::pack(X_N, this->packed_X_N.data(), this->N, 1, false, this->m);

    // Encode the systematic symbols and compare them with the received parity.
    this->__encode(this->packed_X_N.data() + this->n_rdncy, this->bb.data());

    const int field_mask = (1 << this->m) - 1;
    auto p = 0;
    while (p < this->n_rdncy &&
           (rs_symbol_to_int(this->packed_X_N[p], field_mask) == this->bb[p]))
        p++;

    return p == this->n_rdncy;
}

// ==================================================================================== explicit template instantiation
#include "Tools/types.h"
#ifdef AFF3CT_MULTI_PREC
template class aff3ct::module::Encoder_RS<B_8>;
template class aff3ct::module::Encoder_RS<B_16>;
template class aff3ct::module::Encoder_RS<B_32>;
template class aff3ct::module::Encoder_RS<B_64>;
#else
template class aff3ct::module::Encoder_RS<B>;
#endif
// ==================================================================================== explicit template instantiation
