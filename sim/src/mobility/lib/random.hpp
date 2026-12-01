/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef RANDOM_HPP
#define RANDOM_HPP

#include <random>
#include <optional>
#include <tuple>

namespace aerial::sim::mm {
/**
 * @class random is used to provide a way to generate
 *        uniform_real_distribution<double> results using
 *        std::mt19937 engine.
 */
class random final {
public:
  /**
   * random constructor takes ID and an option seed.
   * If seed available, use it with ID, otherwise, use
   * std::random_device::operator() which returns "result_type" and this is used
   * as the seed. std::mt19937 - gen_ is initialized with the seed. \param ID is
   * used in conjunction with the seed. \param s is an optional seed to be used
   * with ID.
   */
  explicit random(const unsigned int ID, const std::optional<unsigned int> s) {
    std::random_device rd;
    std::seed_seq seed(s ? std::seed_seq{*s + ID} : std::seed_seq{rd()});
    gen_ = std::mt19937(seed);
  }
  /**
   * return new random value using the std::uniform_real_distribution<double>.
   * \param min/max are used to initialize the distribution.
   * \return random generated value
   */
  [[nodiscard]] auto get(const double min, const double max) {
    auto dis = std::uniform_real_distribution(min, max);
    return dis(gen_);
  }

  /**
   * \param Container supporting iterator_traits with same ::value_type
   *                  using std::discrete_distribution<double>
   * \return random generated value
   */
  template <typename T, template <typename> class CONTAINER,
            typename = std::enable_if_t<
                std::is_same_v<typename std::iterator_traits<typename CONTAINER<
                                   T>::const_iterator>::value_type,
                               T>,
                void>>
  [[nodiscard]] auto get(const CONTAINER<T> &c) {
    auto dis = std::discrete_distribution<>(c.cbegin(), c.cend());
    return dis(gen_);
  }

  /**
   * Advance state of std::mt19937 member instance
   */
  void advance_state() { std::ignore = gen_(); }

private:
  std::mt19937 gen_{};
};
} // namespace aerial::sim::mm

#endif // ASIM_MM_RANDOM_HPP
