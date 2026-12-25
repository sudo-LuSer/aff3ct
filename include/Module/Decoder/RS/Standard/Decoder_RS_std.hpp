/*!
 * \file
 * \brief Class module::Decoder_RS_std.
 */
#ifndef DECODER_RS_STD
#define DECODER_RS_STD

#include <vector>

#include "Module/Decoder/RS/Decoder_RS.hpp"
#include "Tools/Code/RS/RS_polynomial_generator.hpp"

namespace aff3ct
{
namespace module
{
template<typename B = int, typename R = float>
class Decoder_RS_std : public Decoder_RS<B, R>
{
  public:
    using typename Decoder_RS<B, R>::S; // type used to store packed GF symbols

  private:
    const int reduction;
    const int field_mask;

    std::vector<int> received;
    std::vector<int> syndromes;
    std::vector<int> locator;
    std::vector<int> previous;
    std::vector<int> saved;
    std::vector<int> omega;
    std::vector<int> derivative;
    std::vector<int> alpha_inv;
    std::vector<int> error_positions;
    std::vector<int> error_points;
    std::vector<int> error_values;
    std::vector<int> discrepancy_c;
    std::vector<int> discrepancy_s;
    std::vector<int> discrepancy_products;
    std::vector<int> evaluations;

  public:
    Decoder_RS_std(const int& K, const int& N, const tools::RS_polynomial_generator& GF);
    virtual ~Decoder_RS_std() = default;
    virtual Decoder_RS_std<B, R>* clone() const;

  protected:
    virtual int _decode(S* Y_N, const size_t frame_id);
};
}
}

#endif /* DECODER_RS_STD */
