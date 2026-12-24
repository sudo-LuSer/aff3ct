/*
 * The SIMD Reed-Solomon kernels are adapted from
 * https://github.com/sudo-LuSer/FFT_in_Finite_Fields_Reed_Solomon_Error_Correction.
 * Copyright (c) 2026 Nasr-allah. See LICENSES/RS-implementation-MIT.txt.
 */

#include <algorithm>
#include <string>
#include <type_traits>

#include <mipp.h>

#include "Module/Decoder/RS/Standard/Decoder_RS_std.hpp"

using namespace aff3ct;
using namespace aff3ct::module;

namespace
{
int
get_reduction_polynomial(const tools::RS_polynomial_generator& GF)
{
    // AFF3CT can select a primitive polynomial different from the one used
    // by an external GF implementation. Rebuild the low m polynomial terms
    // from AFF3CT's own coefficient vector so SIMD multiplication uses the
    // exact same field representation as alpha_to/index_of and the encoder.
    const auto& p = GF.get_p();
    int reduction = 0;
    for (auto i = 0; i < GF.get_m(); ++i)
        if (p[static_cast<size_t>(i)] != 0)
            reduction |= (1 << i);
    return reduction;
}

inline int
rs_gf_mul(const int a,
          const int b,
          const std::vector<int>& alpha_to,
          const std::vector<int>& index_of,
          const int order)
{
    if (a == 0 || b == 0) return 0;
    return alpha_to[static_cast<size_t>((index_of[static_cast<size_t>(a)] +
                                         index_of[static_cast<size_t>(b)]) %
                                        order)];
}

inline int
rs_gf_inv(const int a,
          const std::vector<int>& alpha_to,
          const std::vector<int>& index_of,
          const int order)
{
    if (a == 0) return 0;
    return alpha_to[static_cast<size_t>((order - index_of[static_cast<size_t>(a)]) % order)];
}

inline mipp::Reg<int>
rs_gf_mul_simd(mipp::Reg<int> a,
               mipp::Reg<int> b,
               const int m,
               const int reduction,
               const int field_mask)
{
    const mipp::Reg<int> zero(0);
    const mipp::Reg<int> one(1);
    const mipp::Reg<int> red(reduction);
    const mipp::Reg<int> mask(field_mask);
    mipp::Reg<int> product(0);

    // Carry-less polynomial multiplication, followed by reduction modulo
    // the primitive polynomial. All operations are lane-wise.
    for (auto bit = 0; bit < m; ++bit)
    {
        const mipp::Reg<int> b_mask = zero - (b & one);
        product ^= (a & b_mask);

        const mipp::Reg<int> high_bit = (a >> (m - 1)) & one;
        const mipp::Reg<int> reduction_mask = zero - high_bit;
        a = ((a << 1) & mask) ^ (red & reduction_mask);
        b = b >> 1;
    }
    return product;
}

inline void
rs_gf_mul_xor_scalar_range(const int scalar,
                           const int* src,
                           int* dst,
                           const int count,
                           const std::vector<int>& alpha_to,
                           const std::vector<int>& index_of,
                           const int order,
                           const int m,
                           const int reduction,
                           const int field_mask)
{
    constexpr int lanes = mipp::N<int>();
    const int vector_end = (count / lanes) * lanes;
    const mipp::Reg<int> scalar_reg(scalar);

    int i = 0;
    for (; i < vector_end; i += lanes)
    {
        mipp::Reg<int> values;
        mipp::Reg<int> accum;
        values.load(src + i);
        accum.load(dst + i);
        accum ^= rs_gf_mul_simd(scalar_reg, values, m, reduction, field_mask);
        accum.store(dst + i);
    }
    for (; i < count; ++i)
        dst[i] ^= rs_gf_mul(scalar, src[i], alpha_to, index_of, order);
}

inline void
rs_gf_mul_scalar_range(const int scalar,
                       const int* src,
                       int* dst,
                       const int count,
                       const std::vector<int>& alpha_to,
                       const std::vector<int>& index_of,
                       const int order,
                       const int m,
                       const int reduction,
                       const int field_mask)
{
    constexpr int lanes = mipp::N<int>();
    const int vector_end = (count / lanes) * lanes;
    const mipp::Reg<int> scalar_reg(scalar);

    int i = 0;
    for (; i < vector_end; i += lanes)
    {
        mipp::Reg<int> values;
        values.load(src + i);
        rs_gf_mul_simd(scalar_reg, values, m, reduction, field_mask).store(dst + i);
    }
    for (; i < count; ++i)
        dst[i] = rs_gf_mul(scalar, src[i], alpha_to, index_of, order);
}
}

template<typename B, typename R>
Decoder_RS_std<B, R>::Decoder_RS_std(const int& K,
                                     const int& N,
                                     const tools::RS_polynomial_generator& GF)
  : Decoder_RS<B, R>(K, N, GF)
  , reduction(get_reduction_polynomial(GF))
  , field_mask((1 << this->m) - 1)
  , received(this->N_rs)
  , syndromes(2 * this->t)
  , locator(2 * this->t + 1)
  , previous(2 * this->t + 1)
  , saved(2 * this->t + 1)
  , omega(2 * this->t)
  , derivative(2 * this->t)
  , alpha_inv(this->N_rs)
  , error_positions(this->N_rs)
  , error_points(this->N_rs)
  , error_values(this->N_rs)
  , discrepancy_c(2 * this->t)
  , discrepancy_s(2 * this->t)
  , discrepancy_products(2 * this->t)
  , evaluations(mipp::N<int>())
{
    const std::string name = "Decoder_RS_std";
    this->set_name(name);
    for (auto& task : this->tasks)
        task->set_replicability(true);

    for (auto i = 0; i < this->N_rs; ++i)
    {
        const int exponent = (this->N_p2_1 - (i % this->N_p2_1)) % this->N_p2_1;
        this->alpha_inv[static_cast<size_t>(i)] = this->alpha_to[static_cast<size_t>(exponent)];
    }
}

template<typename B, typename R>
Decoder_RS_std<B, R>*
Decoder_RS_std<B, R>::clone() const
{
    auto decoder = new Decoder_RS_std(*this);
    decoder->deep_copy(*this);
    return decoder;
}

template<typename B, typename R>
int
Decoder_RS_std<B, R>::_decode(S* Y_N, const size_t /*frame_id*/)
{
    const int nsym = 2 * this->t;
    const int lanes = mipp::N<int>();

    // Bit_packer stores m-bit symbols in the signed AFF3CT bit type. Convert
    // through the corresponding unsigned type before doing field arithmetic,
    // otherwise symbols with their top bit set become negative array indices.
    using US = typename std::make_unsigned<S>::type;
    for (auto i = 0; i < this->N_rs; ++i)
        this->received[static_cast<size_t>(i)] =
          static_cast<int>(static_cast<US>(Y_N[i]) & static_cast<US>(this->field_mask));

    auto gf_mul = [this](const int a, const int b) {
        return rs_gf_mul(a, b, this->alpha_to, this->index_of, this->N_p2_1);
    };
    auto gf_inv = [this](const int a) {
        return rs_gf_inv(a, this->alpha_to, this->index_of, this->N_p2_1);
    };
    auto poly_eval = [&gf_mul](const int* poly, const int length, const int x) {
        int value = 0;
        for (auto j = length - 1; j >= 0; --j)
            value = gf_mul(value, x) ^ poly[j];
        return value;
    };

    // Evaluate the syndrome polynomial at alpha^1, ..., alpha^(2t).
    // Independent roots are assigned to SIMD lanes.
    auto compute_syndromes = [this, nsym, lanes]() {
        const int vector_end = (nsym / lanes) * lanes;
        for (auto base = 0; base < vector_end; base += lanes)
        {
            mipp::Reg<int> x;
            x.load(this->alpha_to.data() + base + 1);
            mipp::Reg<int> value(0);

            for (auto j = this->N_rs - 1; j >= 0; --j)
            {
                value = rs_gf_mul_simd(value, x, this->m, this->reduction, this->field_mask);
                value ^= mipp::Reg<int>(this->received[static_cast<size_t>(j)]);
            }
            value.store(this->syndromes.data() + base);
        }

        for (auto i = vector_end; i < nsym; ++i)
        {
            const int root = this->alpha_to[static_cast<size_t>(i + 1)];
            int value = 0;
            for (auto j = this->N_rs - 1; j >= 0; --j)
                value = rs_gf_mul(value, root, this->alpha_to, this->index_of, this->N_p2_1) ^
                        this->received[static_cast<size_t>(j)];
            this->syndromes[static_cast<size_t>(i)] = value;
        }
    };

    compute_syndromes();

    bool syn_error = false;
    for (auto value : this->syndromes)
        syn_error |= value != 0;

    if (!syn_error)
    {
        this->last_is_codeword = true;
        return 0;
    }

    this->last_is_codeword = false;

    // Berlekamp-Massey: compute the error-locator polynomial. Coefficients
    // are stored in ascending order, matching the received polynomial.
    std::fill(this->locator.begin(), this->locator.end(), 0);
    std::fill(this->previous.begin(), this->previous.end(), 0);
    this->locator[0] = 1;
    this->previous[0] = 1;

    int L = 0;
    int shift = 1;

    for (auto r = 0; r < nsym; ++r)
    {
        int discrepancy = this->syndromes[static_cast<size_t>(r)];

        for (auto i = 0; i < L; ++i)
        {
            this->discrepancy_c[static_cast<size_t>(i)] = this->locator[static_cast<size_t>(i + 1)];
            this->discrepancy_s[static_cast<size_t>(i)] =
              this->syndromes[static_cast<size_t>(r - i - 1)];
        }

        const int vector_end = (L / lanes) * lanes;
        int i = 0;
        for (; i < vector_end; i += lanes)
        {
            mipp::Reg<int> c_values, s_values;
            c_values.load(this->discrepancy_c.data() + i);
            s_values.load(this->discrepancy_s.data() + i);
            rs_gf_mul_simd(c_values, s_values, this->m, this->reduction, this->field_mask)
              .store(this->discrepancy_products.data() + i);
        }
        for (; i < L; ++i)
            this->discrepancy_products[static_cast<size_t>(i)] =
              gf_mul(this->discrepancy_c[static_cast<size_t>(i)],
                     this->discrepancy_s[static_cast<size_t>(i)]);
        for (i = 0; i < L; ++i)
            discrepancy ^= this->discrepancy_products[static_cast<size_t>(i)];

        if (discrepancy != 0)
        {
            this->saved = this->locator;

            rs_gf_mul_xor_scalar_range(discrepancy,
                                       this->previous.data(),
                                       this->locator.data() + shift,
                                       nsym - shift + 1,
                                       this->alpha_to,
                                       this->index_of,
                                       this->N_p2_1,
                                       this->m,
                                       this->reduction,
                                       this->field_mask);

            if (2 * L <= r)
            {
                L = r + 1 - L;
                const int inverse_discrepancy = gf_inv(discrepancy);

                rs_gf_mul_scalar_range(inverse_discrepancy,
                                       this->saved.data(),
                                       this->previous.data(),
                                       nsym + 1,
                                       this->alpha_to,
                                       this->index_of,
                                       this->N_p2_1,
                                       this->m,
                                       this->reduction,
                                       this->field_mask);
                shift = 1;
            }
            else
                ++shift;
        }
        else
            ++shift;
    }

    if (L <= 0 || L > this->t)
        return 1;

    // Omega(x) = S(x) * Lambda(x) mod x^(2t). This convolution is
    // vectorized over the locator coefficients for each syndrome coefficient.
    std::fill(this->omega.begin(), this->omega.end(), 0);
    for (auto i = 0; i < nsym; ++i)
    {
        const int count = std::min(L + 1, nsym - i);
        const int vector_end = (count / lanes) * lanes;
        const int syndrome = this->syndromes[static_cast<size_t>(i)];
        if (syndrome == 0) continue;

        const mipp::Reg<int> syndrome_reg(syndrome);
        int j = 0;
        for (; j < vector_end; j += lanes)
        {
            mipp::Reg<int> coefficients, accum;
            coefficients.load(this->locator.data() + j);
            accum.load(this->omega.data() + i + j);
            accum ^= rs_gf_mul_simd(syndrome_reg,
                                    coefficients,
                                    this->m,
                                    this->reduction,
                                    this->field_mask);
            accum.store(this->omega.data() + i + j);
        }
        for (; j < count; ++j)
            this->omega[static_cast<size_t>(i + j)] ^=
              gf_mul(syndrome, this->locator[static_cast<size_t>(j)]);
    }

    // Chien search: evaluate Lambda(alpha^-position) in parallel over
    // codeword positions. The scalar tail also uses Horner evaluation.
    int error_count = 0;
    const int vector_end = (this->N_rs / lanes) * lanes;
    for (auto base = 0; base < vector_end; base += lanes)
    {
        mipp::Reg<int> x;
        x.load(this->alpha_inv.data() + base);
        mipp::Reg<int> value(this->locator[static_cast<size_t>(L)]);

        for (auto j = L - 1; j >= 0; --j)
        {
            value = rs_gf_mul_simd(value, x, this->m, this->reduction, this->field_mask);
            value ^= mipp::Reg<int>(this->locator[static_cast<size_t>(j)]);
        }
        value.store(this->evaluations.data());

        for (auto lane = 0; lane < lanes; ++lane)
        {
            if (this->evaluations[static_cast<size_t>(lane)] == 0)
            {
                const int position = base + lane;
                this->error_positions[static_cast<size_t>(error_count)] = position;
                this->error_points[static_cast<size_t>(error_count)] =
                  this->alpha_inv[static_cast<size_t>(position)];
                ++error_count;
            }
        }
    }

    for (auto position = vector_end; position < this->N_rs; ++position)
    {
        const int x = this->alpha_inv[static_cast<size_t>(position)];
        if (poly_eval(this->locator.data(), L + 1, x) == 0)
        {
            this->error_positions[static_cast<size_t>(error_count)] = position;
            this->error_points[static_cast<size_t>(error_count)] = x;
            ++error_count;
        }
    }

    // A degree-L locator must have exactly L roots in the shortened codeword.
    if (error_count != L)
        return 1;

    // Formal derivative in characteristic two: only odd-indexed terms remain.
    std::fill(this->derivative.begin(), this->derivative.end(), 0);
    for (auto j = 1; j <= L; j += 2)
        this->derivative[static_cast<size_t>(j - 1)] = this->locator[static_cast<size_t>(j)];

    // Forney magnitudes: evaluate Omega and Lambda' at every error point.
    const int error_vector_end = (error_count / lanes) * lanes;
    for (auto base = 0; base < error_vector_end; base += lanes)
    {
        mipp::Reg<int> x;
        x.load(this->error_points.data() + base);
        mipp::Reg<int> numerator(this->omega[static_cast<size_t>(nsym - 1)]);
        mipp::Reg<int> denominator(this->derivative[static_cast<size_t>(L - 1)]);

        for (auto j = nsym - 2; j >= 0; --j)
        {
            numerator = rs_gf_mul_simd(numerator, x, this->m, this->reduction, this->field_mask);
            numerator ^= mipp::Reg<int>(this->omega[static_cast<size_t>(j)]);
        }
        for (auto j = L - 2; j >= 0; --j)
        {
            denominator = rs_gf_mul_simd(denominator, x, this->m, this->reduction, this->field_mask);
            denominator ^= mipp::Reg<int>(this->derivative[static_cast<size_t>(j)]);
        }

        numerator.store(this->discrepancy_c.data() + base);
        denominator.store(this->discrepancy_s.data() + base);
    }

    for (auto i = error_vector_end; i < error_count; ++i)
    {
        const int x = this->error_points[static_cast<size_t>(i)];
        this->discrepancy_c[static_cast<size_t>(i)] = poly_eval(this->omega.data(), nsym, x);
        this->discrepancy_s[static_cast<size_t>(i)] = poly_eval(this->derivative.data(), L, x);
    }

    for (auto i = 0; i < error_count; ++i)
    {
        const int denominator = this->discrepancy_s[static_cast<size_t>(i)];
        if (denominator == 0)
            return 1;

        this->error_values[static_cast<size_t>(i)] =
          gf_mul(this->discrepancy_c[static_cast<size_t>(i)], gf_inv(denominator));
    }

    // Apply corrections only after all locations and magnitudes were validated.
    for (auto i = 0; i < error_count; ++i)
    {
        const int position = this->error_positions[static_cast<size_t>(i)];
        this->received[static_cast<size_t>(position)] ^= this->error_values[static_cast<size_t>(i)];
    }

    // Verify the corrected word before reporting successful decoding.
    compute_syndromes();
    for (auto value : this->syndromes)
        if (value != 0)
            return 1;

    for (auto i = 0; i < this->N_rs; ++i)
        Y_N[i] = static_cast<S>(this->received[static_cast<size_t>(i)]);

    this->last_is_codeword = true;
    return 0;
}

// ==================================================================================== explicit template instantiation
#include "Tools/types.h"
#ifdef AFF3CT_MULTI_PREC
template class aff3ct::module::Decoder_RS_std<B_8, Q_8>;
template class aff3ct::module::Decoder_RS_std<B_16, Q_16>;
template class aff3ct::module::Decoder_RS_std<B_32, Q_32>;
template class aff3ct::module::Decoder_RS_std<B_64, Q_64>;
#else
template class aff3ct::module::Decoder_RS_std<B, Q>;
#endif
// ==================================================================================== explicit template instantiation
