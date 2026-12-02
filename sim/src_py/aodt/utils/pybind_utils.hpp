/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <cuda/std/complex>
#include <cuda_runtime.h>

namespace asim {
/**
 * @brief A wrapper class providing read-only access to a container.
 *
 * @tparam T The type of the container (e.g., `std::vector`, `std::list`).
 *
 * @param container A reference to the container to be wrapped.
 */
template <typename T> class read_only_container_ref final {
public:
  /**
   * @brief Constructs a read-only wrapper around the given container.
   *
   * @param container A constant reference to the container to be wrapped.
   */
  explicit read_only_container_ref(const T &container)
      : container_(container) {}

  /**
   * @brief Retrieves the element at the specified index.
   *
   * @param index The zero-based index of the element to retrieve.
   * @return A constant reference to the element at the specified index.
   * @throws std::out_of_range If the index is greater than or equal to the size
   * of the container.
   */
  [[nodiscard]] typename T::const_reference get(const std::size_t index) const {
    if (index >= container_.get().size()) {
      throw std::out_of_range("Index out of range");
    }
    auto it = container_.get().begin();
    std::advance(it, index);
    return *it;
  }

  /**
   * @brief Returns the number of elements in the container.
   *
   * @return The number of elements in the container.
   */
  [[nodiscard]] std::size_t size() const noexcept {
    return container_.get().size();
  }

  /**
   * @brief Returns a const iterator to the beginning of the container.
   *
   * @return A constant iterator to the first element of the container.
   */
  [[nodiscard]] typename T::const_iterator cbegin() const {
    return container_.get().cbegin();
  }

  /**
   * @brief Returns a const iterator to the end of the container.
   *
   * @return A constant iterator to the element past the last element of the
   * container.
   */
  [[nodiscard]] typename T::const_iterator cend() const {
    return container_.get().cend();
  }

private:
  std::reference_wrapper<const T> container_;
};

/**
 * @brief Converts a C-style array to a NumPy array with tied object lifetime.
 *
 * This function converts a C-style array to a NumPy array and ensures that the
 * lifetime of the NumPy array is tied to the specified object. This is
 * particularly useful when the C array is a member variable of a class,
 * preventing it from being prematurely destroyed and ensuring that changes to
 * the NumPy array are reflected in Python code.
 *
 * @tparam T The type of the elements in the C array.
 * @tparam Obj The type of the object to which the array's lifetime will be
 * tied.
 * @tparam N The size of the C array.
 *
 * @param tie_array_lifetime_to_this_obj The object whose lifetime will be tied
 * to the NumPy array.
 * @param arr The C array to be converted to a NumPy array.
 *
 * @return A `pybind11::array_t<T>` object representing the NumPy array with its
 * lifetime tied to the specified object.
 *
 * @warning Ensure that the lifetime of the object passed is valid as long as
 * the NumPy array is in use.
 */
template <typename T, typename Obj, size_t N>
[[nodiscard]] auto c_array_getter(const Obj &tie_array_lifetime_to_this_obj,
                                  const T (&arr)[N]) {
  return pybind11::array_t<T>({N}, {sizeof(T)}, arr,
                              pybind11::cast(&tie_array_lifetime_to_this_obj));
}

/**
 * @brief Sets the values of a C-style array from a NumPy array.
 *
 * This function updates the contents of a C-style array using the values from a
 * NumPy array. It verifies that the NumPy array has the expected shape and
 * throws an exception if the shapes do not match.
 *
 * @tparam T The type of the elements in the C array and the NumPy array.
 * @tparam N The size of the C array.
 *
 * @param arr The C array whose values will be updated.
 * @param np_arr A 1D NumPy array (`pybind11::array_t<T>`) containing the new
 * values.
 *
 * @throws std::invalid_argument If the provided NumPy array does not have the
 * expected shape.
 *
 * @warning Ensure that the shape of the NumPy array matches the size of the C
 * array, otherwise an exception will be thrown.
 */
template <typename T, size_t N>
void c_array_setter(T (&arr)[N], pybind11::array_t<T> np_arr) {
  if (np_arr.ndim() != 1 || np_arr.shape(0) != N) {
    throw std::invalid_argument("Expected a numpy array of shape (" +
                                std::to_string(N) + ")");
  }
  std::copy_n(np_arr.data(), N, std::begin(arr));
}

/**
 * @brief Converts a C-style array of `cuda::std::complex` elements to a NumPy
 * array with tied object lifetime.
 *
 * This function converts a C-style array of `cuda::std::complex` elements to a
 * NumPy array
 * (`pybind11::array_t<std::complex<F>>`) and ensures that the lifetime of the
 * NumPy array is tied to the specified object. This is particularly useful when
 * the C array is a member variable of a class, preventing premature destruction
 * and ensuring that changes to the NumPy array are reflected in Python code.
 *
 * @tparam Obj The type of the object whose lifetime will be tied to the NumPy
 * array.
 * @tparam F The floating-point type (e.g., `float`, `double`) for the complex
 * elements.
 * @tparam N The size of the C array.
 *
 * @param tie_array_lifetime_to_this_obj The object whose lifetime will be tied
 * to the NumPy array.
 * @param arr The C array of `cuda::std::complex` elements to be converted to a
 * NumPy array.
 *
 * @return A `pybind11::array_t<std::complex<F>>` object representing the NumPy
 * array with its lifetime tied to the specified object.
 *
 * @warning Ensure that the lifetime of the object passed is valid as long as
 * the NumPy array is in use.
 */
template <typename Obj, typename F, size_t N>
[[nodiscard]] auto cf_c_array_getter(const Obj &tie_array_lifetime_to_this_obj,
                                     const cuda::std::complex<F> (&arr)[N]) {
  using t = std::complex<F>;
  return pybind11::array_t<t>({N}, {sizeof(t)},
                              reinterpret_cast<const t *>(&arr),
                              pybind11::cast(&tie_array_lifetime_to_this_obj));
}

/**
 * @brief Updates the values of a C-style array of `cuda::std::complex` elements
 * from a NumPy array.
 *
 * This function sets the contents of a C-style array of `cuda::std::complex`
 * elements using the values from a NumPy array
 * (`pybind11::array_t<std::complex<F>>`). It ensures that the NumPy array has
 * the expected shape and throws an exception if the shapes do not match.
 *
 * @tparam F The floating-point type (e.g., `float`, `double`) for the complex
 * elements.
 * @tparam N The size of the C array.
 *
 * @param arr The C array of `cuda::std::complex` elements to be updated.
 * @param numpy_array A 1D NumPy array (`pybind11::array_t<std::complex<F>>`)
 * containing the new values.
 *
 * @throws std::invalid_argument If the provided NumPy array does not have the
 * expected shape.
 *
 * @warning The NumPy array uses `std::complex<F>` elements, so each element is
 * converted to a `cuda::std::complex<F>` type.
 */
template <typename F, size_t N>
void cf_c_array_setter(cuda::std::complex<F> (&arr)[N],
                       pybind11::array_t<std::complex<F>> np_arr) {
  if (np_arr.ndim() != 1 || np_arr.shape(0) != N) {
    throw std::invalid_argument("Expected a numpy array of shape (" +
                                std::to_string(N) + ")");
  }
  // numpy array uses std::complex and we can convert to a cuda::std::complex
  // to be used on the device
  const auto f([](const auto &c) -> cuda::std::complex<F> {
    return cuda::std::complex<F>(c.real(), c.imag());
  });
  std::transform(np_arr.data(), np_arr.data() + N, std::begin(arr), f);
}

/**
 * @brief Converts a 2D C-style array to a NumPy ndarray with tied object
 * lifetime.
 *
 * This function converts a 2D C-style array to a 2D NumPy array
 * (`pybind11::array_t<T>`) and ensures that the lifetime of the NumPy array is
 * tied to the specified object. Since C 2D arrays are stored contiguously in
 * memory, the function flattens the 2D array into a flat array, which is
 * compatible with NumPy's internal representation.
 *
 * @tparam T The type of the elements in the C array.
 * @tparam Obj The type of the object to which the array's lifetime will be
 * tied.
 * @tparam N The number of rows in the 2D C array.
 * @tparam M The number of columns in the 2D C array.
 *
 * @param tie_array_lifetime_to_this_obj The object whose lifetime will be tied
 * to the NumPy array.
 * @param arr The 2D C array to be converted to a NumPy array.
 *
 * @return A `pybind11::array_t<T>` object representing the 2D NumPy array with
 * its lifetime tied to the specified object.
 *
 * @warning Ensure that the lifetime of the object passed is valid as long as
 * the NumPy array is in use.
 */
template <typename T, typename Obj, size_t N, size_t M>
[[nodiscard]] auto c_2d_array_getter(const Obj &tie_array_lifetime_to_this_obj,
                                     const T (&arr)[N][M]) {
  // C 2D arrays are contiguous so we can convert from multi-dimensional
  // array to a flat array, which is how it is stored in numpy.
  return pybind11::array_t<T>({N, M}, {sizeof(T) * M, sizeof(T)},
                              reinterpret_cast<const T *>(arr),
                              pybind11::cast(&tie_array_lifetime_to_this_obj));
}

/**
 * @brief Updates the values of a 2D C-style array from a NumPy ndarray.
 *
 * This function sets the values of a 2D C-style array using the values from a
 * 2D NumPy array
 * (`pybind11::array_t<T>`). It verifies that the NumPy array has the expected
 * shape (2D with dimensions N x M) and throws an exception if the shape does
 * not match.
 *
 * @tparam T The type of the elements in the C array and the NumPy array.
 * @tparam N The number of rows in the 2D C array.
 * @tparam M The number of columns in the 2D C array.
 *
 * @param arr The 2D C array whose values will be updated.
 * @param np_arr A 2D NumPy array (`pybind11::array_t<T>`) containing the new
 * values.
 *
 * @throws std::invalid_argument If the provided NumPy array does not have the
 * expected 2D shape of (N, M).
 *
 * @warning Ensure the shape of the NumPy array matches the dimensions of the C
 * array. Otherwise, an exception will be thrown.
 */
template <typename T, size_t N, size_t M>
void c_2d_array_setter(T (&arr)[N][M], pybind11::array_t<T> np_arr) {
  if (np_arr.ndim() != 2 || np_arr.shape(0) != N || np_arr.shape(1) != M) {
    throw std::invalid_argument("Expected a numpy array of shape (" +
                                std::to_string(N) + ", " + std::to_string(M) +
                                ")");
  }
  auto buf = np_arr.unchecked();
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < M; ++j) {
      arr[i][j] = buf(i, j);
    }
  }
}

/**
 * @brief Converts a C-style array of `float3` structures to a 2D NumPy array
 * with tied object lifetime.
 *
 * This function converts a C-style array of `float3` structures (or similarly
 * structured types) into a 2D NumPy array (`pybind11::array_t<float>`) with
 * dimensions (N, 3), where N is the number of elements in the array. It
 * guarantees proper alignment for the `float3` structure, and casts it to a
 * `float*` to create a contiguous NumPy array.
 *
 * @tparam T The type of the elements in the C array (expected to have `x`, `y`,
 * and `z` members representing `float3` structure).
 * @tparam Obj The type of the object whose lifetime will be tied to the NumPy
 * array.
 * @tparam N The number of elements in the C array.
 *
 * @param tie_array_lifetime_to_this_obj The object whose lifetime will be tied
 * to the NumPy array.
 * @param arr The C array of `float3` structures to be converted to a NumPy
 * array.
 *
 * @return A `pybind11::array_t<float>` object representing a 2D NumPy array of
 * shape (N, 3) with its lifetime tied to the specified object.
 *
 * @warning Ensure that the lifetime of the object passed is valid as long as
 * the NumPy array is in use.
 */
template <typename T, typename Obj, size_t N>
[[nodiscard]] auto
float3_c_array_getter(const Obj &tie_array_lifetime_to_this_obj,
                      const T (&arr)[N]) {
  constexpr size_t cols = 3U;
  // guaranteed alignment on 32 bit boundaries and no padding for
  // float3 struct, so we can safely cast to float*
  return pybind11::array_t<float>(
      {N, cols}, {sizeof(float) * cols, sizeof(float)},
      reinterpret_cast<const float *>(arr),
      pybind11::cast(&tie_array_lifetime_to_this_obj));
}

/**
 * @brief Updates the values of a C-style array of `float3` structures from a 2D
 * NumPy array.
 *
 * This function sets the contents of a C-style array of `float3` structures (or
 * similarly structured types) using the values from a 2D NumPy array
 * (`pybind11::array_t<F>`). It verifies that the NumPy array has the expected
 * shape (N, 3), where N is the number of elements in the C array, and throws an
 * exception if the shapes do not match.
 *
 * @tparam T The type of the elements in the C array (expected to have `x`, `y`,
 * and `z` members).
 * @tparam N The number of elements in the C array.
 * @tparam F The type of the elements in the NumPy array (expected to be `float`
 * or compatible).
 *
 * @param arr The C array of `float3` structures to be updated.
 * @param np_arr A 2D NumPy array (`pybind11::array_t<F>`) containing the new
 * values. The shape must be (N, 3).
 *
 * @throws std::invalid_argument If the provided NumPy array does not have the
 * expected shape of (N, 3).
 *
 * @warning Ensure the shape of the NumPy array matches the dimensions of the C
 * array, otherwise an exception will be thrown.
 */
template <typename T, size_t N, typename F>
void float3_c_array_setter(T (&arr)[N], pybind11::array_t<F> np_arr) {
  if (np_arr.ndim() != 2 || np_arr.shape(0) != N || np_arr.shape(1) != 3) {
    throw std::invalid_argument("Expected a numpy array of shape (" +
                                std::to_string(N) + ", 3)");
  }
  auto buf = np_arr.unchecked();
  for (size_t i = 0; i < N; ++i) {
    arr[i].x = buf(i, 0);
    arr[i].y = buf(i, 1);
    arr[i].z = buf(i, 2);
  }
}

/**
 * @brief Converts a 2D vector of `cuda::std::complex<T>` to a 2D NumPy array.
 *
 * This function converts a 2D vector of `cuda::std::complex<T>` objects into a
 * 2D NumPy array
 * (`pybind11::array_t<std::complex<T>>`). The real and imaginary parts of each
 * element are copied from `cuda::std::complex<T>` to `std::complex<T>` within
 * the NumPy array.
 *
 * @tparam T The floating-point type (e.g., `float`, `double`) for the complex
 * elements.
 *
 * @param vec A 2D vector of `cuda::std::complex<T>` objects to be converted.
 *
 * @return A 2D NumPy array (`pybind11::array_t<std::complex<T>>`) with
 * dimensions corresponding to the input vector.
 */
template <typename T>
[[nodiscard]] auto cf_vec_2d_to_np_arr(
    const std::vector<std::vector<cuda::std::complex<T>>> &vec) {
  const auto rows = vec.size();
  const auto cols = rows > 0 ? vec.at(0).size() : 0;
  pybind11::array_t<std::complex<T>> np_arr({rows, cols});
  auto buf = np_arr.mutable_unchecked();
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      buf(i, j) = std::complex<T>(vec[i][j].real(), vec[i][j].imag());
    }
  }
  return np_arr;
}

/**
 * @brief Converts a 2D NumPy array to a 2D vector of `cuda::std::complex<T>`.
 *
 * This function converts a 2D NumPy array
 * (`pybind11::array_t<std::complex<T>>`) into a 2D vector of
 * `cuda::std::complex<T>` objects. The real and imaginary parts of each element
 * are copied from `std::complex<T>` within the NumPy array to
 * `cuda::std::complex<T>`.
 *
 * @tparam T The floating-point type (e.g., `float`, `double`) for the complex
 * elements.
 *
 * @param arr A 2D NumPy array (`pybind11::array_t<std::complex<T>>`) to be
 * converted.
 *
 * @return A 2D vector of `cuda::std::complex<T>` objects with dimensions
 * corresponding to the input array.
 */
template <typename T>
[[nodiscard]] std::vector<std::vector<cuda::std::complex<T>>>
np_arr_to_cf_vec_2d(const pybind11::array_t<std::complex<T>> &arr) {
  auto buf = arr.unchecked();
  const auto rows = buf.shape(0);
  const auto cols = buf.shape(1);

  std::vector<std::vector<cuda::std::complex<T>>> result;
  result.reserve(rows);

  for (size_t i = 0; i < rows; ++i) {
    std::vector<cuda::std::complex<T>> row;
    row.reserve(cols);
    for (size_t j = 0; j < cols; ++j) {
      const auto &c = buf(i, j);
      row.emplace_back(c.real(), c.imag());
    }
    result.push_back(std::move(row));
  }
  return result;
}

/**
 * @brief Converts a 1D vector of `cuda::std::complex<T>` to a 1D NumPy array.
 *
 * This function converts a vector of `cuda::std::complex<T>` objects into a
 * 1D NumPy array (`pybind11::array_t<std::complex<T>>`). The real and imaginary
 * parts of each element are copied from `cuda::std::complex<T>` to
 * `std::complex<T>` within the NumPy array.
 *
 * @tparam T The floating-point type (e.g., `float`, `double`) for the complex
 * elements.
 *
 * @param vec A vector of `cuda::std::complex<T>` objects to be converted.
 *
 * @return A 1D NumPy array (`pybind11::array_t<std::complex<T>>`) with length
 * corresponding to the input vector.
 */
template <typename T>
[[nodiscard]] auto
cf_vec_to_np_arr(const std::vector<cuda::std::complex<T>> &vec) {
  pybind11::array_t<std::complex<T>> np_arr(vec.size());
  const auto f = [](const auto &c) {
    return std::complex<T>(c.real(), c.imag());
  };
  std::transform(vec.cbegin(), vec.cend(), np_arr.mutable_data(), f);
  return np_arr;
}

/**
 * @brief Converts a 1D vector of `cuda::std::complex<T>` to a 1D NumPy array.
 *
 * This function converts a vector of `cuda::std::complex<T>` objects into a
 * 1D NumPy array (`pybind11::array_t<std::complex<T>>`). The real and imaginary
 * parts of each element are copied from `cuda::std::complex<T>` to
 * `std::complex<T>` within the NumPy array.
 *
 * @tparam T The floating-point type (e.g., `float`, `double`) for the complex
 * elements.
 *
 * @param vec A vector of `cuda::std::complex<T>` objects to be converted.
 *
 * @return A 1D NumPy array (`pybind11::array_t<std::complex<T>>`) with length
 * corresponding to the input vector.
 */
template <typename T>
[[nodiscard]] std::vector<cuda::std::complex<T>>
np_arr_to_cf_vec(const pybind11::array_t<std::complex<T>> &arr) {
  std::vector<cuda::std::complex<T>> result;
  result.reserve(arr.size());
  const auto f = [](const auto &c) {
    return cuda::std::complex<T>(c.real(), c.imag());
  };
  std::transform(arr.data(), arr.data() + arr.size(),
                 std::back_inserter(result), f);
  return result;
}

/**
 * @brief Converts a 1D NumPy array to a C++ `std::vector`.
 *
 * This function converts a 1D NumPy array (`pybind11::array_t<T>`) into a C++
 * `std::vector<T>`. It ensures that the input array is 1D and throws an
 * exception if the shape is incorrect.
 *
 * @tparam T The type of elements in the NumPy array and the resulting
 * `std::vector`.
 *
 * @param np_arr A 1D NumPy array (`pybind11::array_t<T>`) to be converted to a
 * `std::vector<T>`.
 *
 * @return A `std::vector<T>` containing the elements of the NumPy array.
 *
 * @throws std::invalid_argument If the input NumPy array is not 1D.
 */
template <typename T>
[[nodiscard]] auto np_arr_to_vec(pybind11::array_t<T> np_arr) {
  if (np_arr.ndim() != 1) {
    throw std::invalid_argument("Expected a 1d numpy array");
  }
  std::vector<T> vec(np_arr.data(), np_arr.data() + np_arr.shape(0));
  return vec;
}

/**
 * @brief Converts a vector of type T to a 1D NumPy array.
 *
 * This function creates a NumPy array from a standard vector by copying all
 * elements directly into the array's buffer.
 *
 * @tparam T The type of elements in the vector.
 *
 * @param vec The input vector to be converted.
 *
 * @return A 1D NumPy array containing the elements from the input vector.
 */
template <typename T>
[[nodiscard]] auto vec_to_np_arr(const std::vector<T> &vec) {
  pybind11::array_t<T> np_arr(vec.size());
  auto buf = np_arr.mutable_unchecked();
  std::copy(vec.begin(), vec.end(), buf.mutable_data(0));
  return np_arr;
}

/**
 * @brief Converts a vector of 3D vectors to a 2D NumPy array.
 *
 * This function flattens a vector of 3D vectors into a 2D NumPy array where
 * each row represents a single 3D vector (x, y, z components).
 *
 * @tparam T The type for the array elements.
 * @tparam Vec3T The 3D vector type containing x, y, z components.
 *
 * @param input Vector of 3D vectors to be converted.
 *
 * @return A 2D NumPy array with shape (N, 3) where N is the number of input
 * vectors.
 */
template <typename T, typename Vec3T>
[[nodiscard]] auto vec3_to_np_arr(const std::vector<Vec3T> &input) {
  std::vector<T> flattened;
  flattened.reserve(input.size() * 3);
  for (const auto &v : input) {
    flattened.push_back(v.x);
    flattened.push_back(v.y);
    flattened.push_back(v.z);
  }
  constexpr size_t inner_dim = 3;
  return pybind11::array_t<T>({input.size(), inner_dim}, flattened.data());
}

/**
 * @brief Converts a 2D NumPy array to a vector of 3D vectors.
 *
 * This function converts a 2D NumPy array with shape (N, 3) into a vector of
 * 3D vectors, where each row in the array becomes a single 3D vector.
 *
 * @tparam T The type of the array elements.
 * @tparam Vec3T The 3D vector type to store x, y, z components.
 *
 * @param input A 2D NumPy array with shape (N, 3).
 * @throw std::runtime_error if input array does not have shape (N, 3).
 *
 * @return A vector of 3D vectors containing the data from the input array.
 */
template <typename T, typename Vec3T>
[[nodiscard]] auto np_arr_to_vec3(const pybind11::array_t<T> &input) {
  if (input.ndim() != 2 || input.shape(1) != 3)
    throw std::runtime_error("Input must be Nx3 array");

  std::vector<Vec3T> result;
  const auto len = input.shape(0);
  result.reserve(len);

  for (int i = 0; i < len; ++i) {
    result.emplace_back(Vec3T{input.at(i, 0), input.at(i, 1), input.at(i, 2)});
  }
  return result;
}

/**
 * @brief Converts a vector of pairs to a 2D NumPy array.
 *
 * This function converts a vector of pairs into a 2D NumPy array where each
 * row contains the first and second elements of a pair.
 *
 * @tparam T The type of elements in the pairs.
 *
 * @param input Vector of pairs to be converted.
 *
 * @return A 2D NumPy array with shape (N, 2) where N is the number of input
 * pairs.
 */
template <typename T>
[[nodiscard]] auto
pair_vec_to_np_arr(const std::vector<std::pair<T, T>> &input) {
  std::vector<T> flattened;
  flattened.reserve(input.size() * 2);
  for (const auto &p : input) {
    flattened.push_back(p.first);
    flattened.push_back(p.second);
  }
  constexpr size_t inner_dim = 2;
  return pybind11::array_t<T>({input.size(), inner_dim}, flattened.data());
}

/**
 * @brief Converts a 2D NumPy array to a vector of pairs.
 *
 * This function converts a 2D NumPy array with shape (N, 2) into a vector of
 * pairs, where each row in the array becomes a single pair.
 *
 * @tparam T The type of the array elements.
 *
 * @param input A 2D NumPy array with shape (N, 2).
 * @throw std::runtime_error if input array does not have shape (N, 2).
 *
 * @return A vector of pairs containing the data from the input array.
 */
template <typename T>
[[nodiscard]] auto np_arr_to_pair_vec(const pybind11::array_t<T> &input) {
  if (input.ndim() != 2 || input.shape(1) != 2)
    throw std::runtime_error("Input must be Nx2 array");

  std::vector<std::pair<T, T>> result;
  const auto len = input.shape(0);
  result.reserve(len);

  for (int i = 0; i < len; ++i) {
    result.emplace_back(input.at(i, 0), input.at(i, 1));
  }
  return result;
}

/**
 * @brief Converts a 2D NumPy array to a C++ `std::vector<std::vector<T>>`.
 *
 * This function converts a 2D NumPy array (`pybind11::array_t<T>`) into a C++
 * 2D vector
 * (`std::vector<std::vector<T>>`). It ensures that the input array is 2D and
 * throws an exception if the shape is incorrect.
 *
 * @tparam T The type of elements in the NumPy array and the resulting 2D
 * `std::vector`.
 *
 * @param np_arr A 2D NumPy array (`pybind11::array_t<T>`) to be converted to a
 * 2D `std::vector`.
 *
 * @return A `std::vector<std::vector<T>>` containing the elements of the NumPy
 * array.
 *
 * @throws std::invalid_argument If the input NumPy array is not 2D.
 */
template <typename T>
[[nodiscard]] auto np_arr_to_2d_vec(pybind11::array_t<T> np_arr) {
  if (np_arr.ndim() != 2) {
    throw std::invalid_argument("Expected a 2d numpy array");
  }
  std::vector<std::vector<T>> vec{};
  const auto s0 = np_arr.shape(0);
  const auto s1 = np_arr.shape(1);
  auto buf = np_arr.unchecked();
  vec.resize(s0);
  for (size_t i = 0; i < s0; ++i) {
    vec.at(i).resize(s1);
    for (size_t j = 0; j < s1; ++j) {
      vec.at(i).at(j) = buf(i, j);
    }
  }
  return vec;
}

/**
 * @brief Converts a C++ `std::vector<std::vector<T>>` to a 2D NumPy array.
 *
 * This function converts a C++ 2D vector (`std::vector<std::vector<T>>`) into a
 * NumPy array (`pybind11::array_t<T>`). It handles vectors of varying inner
 * dimensions by finding the maximum inner dimension and padding shorter rows
 * with zeros.
 *
 * @tparam T The type of elements in the input vector and resulting NumPy array.
 *
 * @param vec A `std::vector<std::vector<T>>` to be converted to a NumPy array.
 *
 * @return A 2D NumPy array (`pybind11::array_t<T>`) containing the elements of
 * the input vector.
 *
 * @throws std::invalid_argument If the input vector is empty.
 */
template <typename T>
[[nodiscard]] pybind11::array_t<T>
vec_2d_to_np_arr(const std::vector<std::vector<T>> &vec) {
  if (vec.empty()) {
    throw std::invalid_argument("Input vector is empty");
  }

  const size_t rows = vec.size();
  size_t max_cols = 0;
  for (const auto &row : vec) {
    max_cols = std::max(max_cols, row.size());
  }

  pybind11::array_t<T> result({rows, max_cols});
  auto buf = result.mutable_unchecked();

  for (size_t i = 0; i < rows; ++i) {
    const auto &row = vec[i];
    const auto cols = row.size();
    for (size_t j = 0; j < cols; ++j) {
      buf(i, j) = row[j];
    }
    // pad remaining elements with zero if jagged vector
    for (size_t j = cols; j < max_cols; ++j) {
      buf(i, j) = T{};
    }
  }

  return result;
}

/**
 * @brief Converts a vector of `intptr_t` to a vector of type `T`.
 *
 * This function is useful for converting device pointers or CUDA streams
 * between Python and C++ code. Each element in the input vector is
 * reinterpret_cast to type `T` and stored in the output vector.
 *
 * @tparam T The target type to which the intptr_t values will be cast.
 * @param ivec The input vector containing `intptr_t` values.
 * @return A vector of type `T` containing the converted pointers.
 *
 * @warning Ensure that the conversion between `intptr_t` and `T` is valid,
 * as improper casting may lead to undefined behavior.
 */
template <typename T>
[[nodiscard]] auto iptr_to_vec(const std::vector<intptr_t> &ivec) {
  std::vector<T> ovec{};
  ovec.reserve(ivec.size());
  for (auto &ptr : ivec) {
    ovec.push_back(reinterpret_cast<T>(ptr));
  }
  return ovec;
}

/**
 * @brief Copies solver-side pointers in `ovec` back into a Python `IPtrVec`.
 *
 * Bindings convert the caller's `IPtrVec` with `iptr_to_vec`, pass that C++
 * copy into `AerialEMSolver`, then call this to write mutated pointers into
 * the original Python vector (`ivec` is that object, by reference).
 *
 * `allocateDeviceMemForResults` may grow the C++ copy to one slot per selected
 * RU even when the caller passed an empty `IPtrVec` (CIR-only DT alloc). This
 * therefore resizes `ivec` to `ovec.size()` before writing: grow so empty
 * callers do not throw `vector::_M_range_check` on `at(0)`, shrink so a shorter
 * solver output cannot leave a stale tail of device pointers in Python.
 *
 * @tparam T Pointer type stored in `ovec` (e.g. `d_complex *`, `float *`).
 * @param ovec Solver-side pointer vector (source).
 * @param ivec Python-facing `intptr_t` vector (destination; resized to match).
 *
 * @warning Elements of `ovec` must be safely `reinterpret_cast` to `intptr_t`.
 */
template <typename T>
void copy_back_iptrs(const std::vector<T> &ovec, std::vector<intptr_t> &ivec) {
  // Exact-size copy-back: grow empty IPtrVecs; drop leftover slots if ovec
  // shrank.
  ivec.resize(ovec.size());
  for (size_t i = 0; i < ovec.size(); ++i) {
    ivec[i] = reinterpret_cast<intptr_t>(ovec[i]);
  }
}

template <typename T>
void bind_picklable_vector(pybind11::module &m, const char *name,
                           const char *doc) {
  pybind11::bind_vector<std::vector<T>>(m, name, doc)
      .def(pybind11::pickle(
          [](const std::vector<T> &v) {
            const auto vlen = v.size();
            pybind11::tuple result(vlen);
            for (size_t i = 0; i < vlen; i++) {
              result[i] = pybind11::cast(v[i]);
            }
            return result;
          },
          [](pybind11::tuple t) {
            std::vector<T> result;
            result.reserve(t.size());
            for (const auto &item : t) {
              result.push_back(item.cast<T>());
            }
            return result;
          }));
}

template <typename T>
void bind_picklable_vector_2d(pybind11::module &m, const char *name,
                              const char *doc) {
  pybind11::bind_vector<std::vector<std::vector<T>>>(m, name, doc)
      .def(pybind11::pickle(
          [](const std::vector<std::vector<T>> &v) {
            const auto vlen = v.size();
            pybind11::tuple result(vlen);
            for (size_t i = 0; i < vlen; i++) {
              const auto &inner = v[i];
              const auto ilen = inner.size();
              pybind11::tuple inner_tuple(ilen);
              for (size_t j = 0; j < ilen; j++) {
                inner_tuple[j] = pybind11::cast(inner[j]);
              }
              result[i] = inner_tuple;
            }
            return result;
          },
          [](pybind11::tuple t) {
            std::vector<std::vector<T>> result;
            result.reserve(t.size());
            for (const auto &inner : t) {
              pybind11::tuple inner_tuple = inner.cast<pybind11::tuple>();
              std::vector<T> inner_vec;
              inner_vec.reserve(inner_tuple.size());
              for (const auto &item : inner_tuple) {
                inner_vec.push_back(item.cast<T>());
              }
              result.push_back(inner_vec);
            }
            return result;
          }));
}

} // namespace asim
