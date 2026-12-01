/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include "fmt/format.h"
#include "pybind_utils.hpp"
#include "utils_bindings.hpp"

namespace py = pybind11;

namespace {
template <typename T>
void bind_basic_vector(py::module &m, const char *name, const char *doc) {
  py::bind_vector<std::vector<T>>(m, name, doc, py::module_local(false))
      .def(py::pickle(
          [](const std::vector<T> &v) {
            py::list state;
            for (const auto &item : v) {
              state.append(item);
            }
            return state;
          },
          [](py::list state) {
            std::vector<T> result;
            result.reserve(py::len(state));
            for (const auto &item : state) {
              result.push_back(item.template cast<T>());
            }
            return result;
          }));
}

template <typename T, typename Vec3T>
void bind_vec3_vector(py::module &m, const char *name, const char *doc) {
  py::bind_vector<std::vector<Vec3T>>(m, name, doc, py::module_local(false))
      .def(py::pickle(
          [](const std::vector<Vec3T> &v) {
            return asim::vec3_to_np_arr<T, Vec3T>(v);
          },
          [](py::array_t<T> arr) {
            return asim::np_arr_to_vec3<T, Vec3T>(arr);
          }));
}

template <typename T>
void bind_complex_vector(py::module &m, const char *name, const char *doc) {
  py::bind_vector<std::vector<cuda::std::complex<T>>>(m, name, doc,
                                                      py::module_local(false))
      .def(py::pickle(
          [](const std::vector<cuda::std::complex<T>> &v) {
            py::list state;
            for (const auto &item : v) {
              state.append(py::make_tuple(item.real(), item.imag()));
            }
            return state;
          },
          [](py::list state) {
            std::vector<cuda::std::complex<T>> result;
            result.reserve(py::len(state));
            for (const auto &item : state) {
              auto tup = item.template cast<py::tuple>();
              result.push_back(cuda::std::complex<T>(
                  tup[0].template cast<T>(), tup[1].template cast<T>()));
            }
            return result;
          }));
}

template <typename T>
void bind_complex_2d_vector(py::module &m, const char *name, const char *doc) {
  py::bind_vector<std::vector<std::vector<cuda::std::complex<T>>>>(
      m, name, doc, py::module_local(false))
      .def(py::pickle(
          [](const std::vector<std::vector<cuda::std::complex<T>>> &v) {
            return asim::cf_vec_2d_to_np_arr<T>(v);
          },
          [](py::array_t<std::complex<T>> arr) {
            return asim::np_arr_to_cf_vec_2d<T>(arr);
          }));
}

template <typename T>
void bind_2d_vector(py::module &m, const char *name, const char *doc) {
  py::bind_vector<std::vector<std::vector<T>>>(m, name, doc,
                                               py::module_local(false))
      .def(py::pickle(
          [](const std::vector<std::vector<T>> &v) {
            return asim::vec_2d_to_np_arr<T>(v);
          },
          [](py::array_t<T> arr) { return asim::np_arr_to_2d_vec<T>(arr); }));
}

template <typename T>
void bind_jagged_2d_vector(py::module_ &m, const char *name, const char *doc) {
  using Wrapper = Jagged2D<T>;
  using Vec2D = std::vector<std::vector<T>>;

  py::class_<Wrapper>(m, name, doc)
      .def(py::init<>())

      // Construct from Python list-of-lists
      .def(py::init([](py::sequence outer) {
        Vec2D result;
        result.reserve(py::len(outer));

        for (py::handle inner_obj : outer) {
          py::sequence inner = py::cast<py::sequence>(inner_obj);
          std::vector<T> inner_vec;
          inner_vec.reserve(py::len(inner));
          for (py::handle v : inner) {
            inner_vec.push_back(py::cast<T>(v));
          }
          result.push_back(std::move(inner_vec));
        }

        Wrapper w;
        w.data = std::move(result);
        return w;
      }))

      // len(obj)
      .def("__len__", [](const Wrapper &w) { return w.data.size(); })

      // obj[i] -> list-like view of inner vector
      .def("__getitem__",
           [](const Wrapper &w, std::size_t i) {
             if (i >= w.data.size())
               throw py::index_error();
             // Let <pybind11/stl.h> convert std::vector<T> to list
             return w.data[i];
           })

      // (optional) expose underlying data for C++ interop
      .def_property_readonly(
          "data", [](Wrapper &w) -> Vec2D & { return w.data; },
          py::return_value_policy::reference_internal)

      // pickle support: store as list-of-lists
      .def(py::pickle(
          [](const Wrapper &w) { // __getstate__
            py::list outer;
            for (const auto &inner : w.data) {
              py::list inner_list;
              for (const auto &val : inner) {
                inner_list.append(val);
              }
              outer.append(inner_list);
            }
            return outer;
          },
          [](py::list outer) { // __setstate__
            Vec2D result;
            result.reserve(py::len(outer));
            for (py::handle inner_obj : outer) {
              py::list inner_list = py::cast<py::list>(inner_obj);
              std::vector<T> inner_vec;
              inner_vec.reserve(py::len(inner_list));
              for (py::handle v : inner_list) {
                inner_vec.push_back(py::cast<T>(v));
              }
              result.push_back(std::move(inner_vec));
            }
            Wrapper w;
            w.data = std::move(result);
            return w;
          }));
}

template <typename T>
void bind_jagged_3d_vector(py::module_ &m, const char *name, const char *doc) {
  using Wrapper = Jagged3D<T>;
  using Vec3D = std::vector<std::vector<std::vector<T>>>;
  using Vec2D = std::vector<std::vector<T>>;

  py::class_<Wrapper>(m, name, doc)
      .def(py::init<>())

      // Construct from Python list-of-list-of-lists
      .def(py::init([](py::sequence outer) {
        Vec3D result;
        result.reserve(py::len(outer));

        for (py::handle mid_obj : outer) {
          py::sequence mid = py::cast<py::sequence>(mid_obj);
          Vec2D mid_vec;
          mid_vec.reserve(py::len(mid));

          for (py::handle inner_obj : mid) {
            py::sequence inner = py::cast<py::sequence>(inner_obj);
            std::vector<T> inner_vec;
            inner_vec.reserve(py::len(inner));
            for (py::handle v : inner) {
              inner_vec.push_back(py::cast<T>(v));
            }
            mid_vec.push_back(std::move(inner_vec));
          }
          result.push_back(std::move(mid_vec));
        }

        Wrapper w;
        w.data = std::move(result);
        return w;
      }))

      // len(obj)
      .def("__len__", [](const Wrapper &w) { return w.data.size(); })

      // obj[i] -> 2D slice (list of lists)
      .def("__getitem__",
           [](const Wrapper &w, std::size_t i) {
             if (i >= w.data.size())
               throw py::index_error();
             return w.data[i];
           })

      // expose underlying data for C++ interop
      .def_property_readonly(
          "data", [](Wrapper &w) -> Vec3D & { return w.data; },
          py::return_value_policy::reference_internal)

      // pickle support
      .def(py::pickle(
          [](const Wrapper &w) {
            py::list outer;
            for (const auto &mid : w.data) {
              py::list mid_list;
              for (const auto &inner : mid) {
                py::list inner_list;
                for (const auto &val : inner) {
                  inner_list.append(val);
                }
                mid_list.append(inner_list);
              }
              outer.append(mid_list);
            }
            return outer;
          },
          [](py::list outer) {
            Vec3D result;
            result.reserve(py::len(outer));
            for (py::handle mid_obj : outer) {
              py::list mid_list = py::cast<py::list>(mid_obj);
              Vec2D mid_vec;
              mid_vec.reserve(py::len(mid_list));
              for (py::handle inner_obj : mid_list) {
                py::list inner_list = py::cast<py::list>(inner_obj);
                std::vector<T> inner_vec;
                inner_vec.reserve(py::len(inner_list));
                for (py::handle v : inner_list) {
                  inner_vec.push_back(py::cast<T>(v));
                }
                mid_vec.push_back(std::move(inner_vec));
              }
              result.push_back(std::move(mid_vec));
            }
            Wrapper w;
            w.data = std::move(result);
            return w;
          }));
}
} // namespace

PYBIND11_MODULE(_utils, m) {
  // Set module_local(false) so other modules can import these opaque types
  py::bind_vector<std::vector<std::string>>(
      m, "StringVec", "Opaque type for string vector", py::module_local(false))
      .def(py::pickle(
          [](const std::vector<std::string> &v) {
            py::list state;
            for (const auto &item : v) {
              state.append(item);
            }
            return state;
          },
          [](py::list state) {
            std::vector<std::string> v;
            v.reserve(len(state));
            for (const auto &item : state) {
              v.push_back(item.cast<std::string>());
            }
            return v;
          }));

  py::bind_vector<std::vector<std::pair<std::string, std::string>>>(
      m, "StringPairVec", "Opaque type for string pair vector",
      py::module_local(false))
      .def(py::pickle(
          [](const std::vector<std::pair<std::string, std::string>> &v) {
            py::list result;
            for (const auto &[key, value] : v) {
              result.append(py::make_tuple(key, value));
            }
            return result;
          },
          [](py::list l) {
            std::vector<std::pair<std::string, std::string>> result;
            for (const auto &item : l) {
              result.push_back(
                  item.cast<std::pair<std::string, std::string>>());
            }
            return result;
          }));

  py::bind_vector<std::vector<std::pair<int32_t, int32_t>>>(
      m, "IntPairVec", "Opaque type for int32 pair vector",
      py::module_local(false))
      .def(py::pickle(
          [](const std::vector<std::pair<int32_t, int32_t>> &v) {
            return asim::pair_vec_to_np_arr(v);
          },
          [](py::array_t<int32_t> arr) {
            return asim::np_arr_to_pair_vec(arr);
          }));

  bind_2d_vector<uint16_t>(m, "U162DVec", "Opaque type for 2D uint16 vector");
  bind_complex_2d_vector<float>(m, "DeviceComplex2DVec",
                                "Opaque type for 2D device complex vector");
  bind_complex_vector<float>(m, "DeviceComplexVec",
                             "Opaque type for device complex vector");
  bind_basic_vector<int32_t>(m, "I32Vec", "Opaque type for int32 vector");
  bind_basic_vector<uint32_t>(m, "U32Vec", "Opaque type for uint32 vector");
  bind_basic_vector<intptr_t>(m, "IPtrVec", "Opaque type for intptr vector");
  bind_basic_vector<float>(m, "FloatVec", "Opaque type for float vector");
  bind_basic_vector<uint16_t>(m, "U16Vec", "Opaque type for uint16 vector");
  bind_vec3_vector<float, float3>(m, "Float3Vec",
                                  "Opaque type for float3 vector");
  bind_vec3_vector<int32_t, int3>(m, "Int3Vec", "Opaque type for int3 vector");

  bind_jagged_2d_vector<int32_t>(m, "I32VecVec",
                                 "Opaque type for jagged int32 vector");
  bind_jagged_2d_vector<uint32_t>(m, "U32VecVec",
                                  "Opaque type for jagged uint32 vector");
  bind_jagged_3d_vector<uint32_t>(m, "U32Vec3D",
                                  "Opaque type for 3D jagged uint32 vector");

  py::class_<int2>(m, "Int2", py::module_local(false),
                   "Container representing 2 int32s")
      .def(py::init<int32_t, int32_t>(), py::arg("x"), py::arg("y"))
      .def_readwrite("x", &int2::x, "int32")
      .def_readwrite("y", &int2::y, "int32")
      .def("__eq__", [](const int2 &a,
                        const int2 &b) { return a.x == b.x && a.y == b.y; })
      .def("__ne__", [](const int2 &a,
                        const int2 &b) { return !(a.x == b.x && a.y == b.y); })
      .def("__repr__",
           [](const int2 &f) {
             return fmt::format("<Int2(x={}, y={})>", f.x, f.y);
           })
      .def(py::pickle([](const int2 &p) { return py::make_tuple(p.x, p.y); },
                      [](py::tuple t) {
                        if (t.size() != 2) {
                          throw std::runtime_error("Tuple must be length 2");
                        }
                        return int2{t[0].cast<int32_t>(), t[1].cast<int32_t>()};
                      }));

  py::class_<int3>(m, "Int3", py::module_local(false),
                   "Container representing 3 float32s")
      .def(py::init<int32_t, int32_t, int32_t>(), py::arg("x"), py::arg("y"),
           py::arg("z"))
      .def_readwrite("x", &int3::x, "int32")
      .def_readwrite("y", &int3::y, "int32")
      .def_readwrite("z", &int3::z, "int32")
      .def("__eq__",
           [](const int3 &a, const int3 &b) {
             return a.x == b.x && a.y == b.y && a.z == b.z;
           })
      .def("__ne__",
           [](const int3 &a, const int3 &b) {
             return !(a.x == b.x && a.y == b.y && a.z == b.z);
           })
      .def("__repr__",
           [](const int3 &f) {
             return fmt::format("<Int3(x={}, y={}, z={})>", f.x, f.y, f.z);
           })
      .def(py::pickle(
          [](const int3 &p) { return py::make_tuple(p.x, p.y, p.z); },
          [](py::tuple t) {
            if (t.size() != 3) {
              throw std::runtime_error("Tuple must be of length 3");
            }
            return int3{t[0].cast<int32_t>(), t[1].cast<int32_t>(),
                        t[2].cast<int32_t>()};
          }));

  py::class_<float2>(m, "Float2", py::module_local(false),
                     "Container representing 2 float32s")
      .def(py::init<float, float>(), py::arg("x"), py::arg("y"))
      .def_readwrite("x", &float2::x, "float32")
      .def_readwrite("y", &float2::y, "float32")
      .def("__eq__", [](const float2 &a,
                        const float2 &b) { return a.x == b.x && a.y == b.y; })
      .def("__ne__",
           [](const float2 &a, const float2 &b) {
             return !(a.x == b.x && a.y == b.y);
           })
      .def("__repr__",
           [](const float2 &f) {
             return fmt::format("<Float2(x={}, y={})>", f.x, f.y);
           })
      .def(py::pickle([](const float2 &p) { return py::make_tuple(p.x, p.y); },
                      [](py::tuple t) {
                        if (t.size() != 2) {
                          throw std::runtime_error("Tuple must be of length 2");
                        }
                        return float2{t[0].cast<float>(), t[1].cast<float>()};
                      }));

  py::class_<float3>(m, "Float3", py::module_local(false),
                     "Container representing 3 float32s")
      .def(py::init<float, float, float>(), py::arg("x"), py::arg("y"),
           py::arg("z"))
      .def_readwrite("x", &float3::x, "float32")
      .def_readwrite("y", &float3::y, "float32")
      .def_readwrite("z", &float3::z, "float32")
      .def("__eq__",
           [](const float3 &a, const float3 &b) {
             return a.x == b.x && a.y == b.y && a.z == b.z;
           })
      .def("__ne__",
           [](const float3 &a, const float3 &b) {
             return !(a.x == b.x && a.y == b.y && a.z == b.z);
           })
      .def("__repr__",
           [](const float3 &f) {
             return fmt::format("<Float3(x={}, y={}, z={})>", f.x, f.y, f.z);
           })
      .def(py::pickle(
          [](const float3 &f) { return py::make_tuple(f.x, f.y, f.z); },
          [](py::tuple t) {
            if (t.size() != 3) {
              throw std::runtime_error("Tuple must be of length 3");
            }
            return float3{t[0].cast<float>(), t[1].cast<float>(),
                          t[2].cast<float>()};
          }));

  py::class_<cuda::std::complex<float>>(m, "DeviceComplex",
                                        py::module_local(false),
                                        "Device float32 complex data type")
      .def(py::init<float, float>())
      .def_property(
          "real", [](const cuda::std::complex<float> &c) { return c.real(); },
          [](cuda::std::complex<float> &c, float r) { c.real(r); },
          "Real part (float32)")
      .def_property(
          "imag", [](const cuda::std::complex<float> &c) { return c.imag(); },
          [](cuda::std::complex<float> &c, float i) { c.imag(i); },
          "Imaginary part (float32)")
      .def(
          "__eq__",
          [](const cuda::std::complex<float> &a,
             const cuda::std::complex<float> &b) { return a == b; },
          "Equality check")
      .def(
          "__ne__",
          [](const cuda::std::complex<float> &a,
             const cuda::std::complex<float> &b) { return !(a == b); },
          "Non-equality check")
      .def("__repr__",
           [](const cuda::std::complex<float> &d) {
             return fmt::format("<DeviceComplex(real={}, imag={})>", d.real(),
                                d.imag());
           })
      .def(py::pickle(
          [](const cuda::std::complex<float> &c) {
            return py::make_tuple(c.real(), c.imag());
          },
          [](py::tuple t) {
            if (t.size() != 2) {
              throw std::runtime_error("Tuple must be length 2");
            }
            cuda::std::complex<float> c;
            c.real(t[0].cast<float>());
            c.imag(t[1].cast<float>());
            return c;
          }))
      .def(
          "__mul__",
          [](const cuda::std::complex<float> &c, float f) {
            return cuda::std::complex<float>(c.real() * f, c.imag() * f);
          },
          "Multiplication operator overload")
      .def(
          "__rmul__",
          [](const cuda::std::complex<float> &c, float f) {
            return cuda::std::complex<float>(c.real() * f, c.imag() * f);
          },
          "Right-hand side multiplication operator overload")
      .def(
          "__truediv__",
          [](const cuda::std::complex<float> &c, float f) {
            return cuda::std::complex<float>(c.real() / f, c.imag() / f);
          },
          "Division operator overload")
      .def(
          "__rtruediv__",
          [](const cuda::std::complex<float> &c, float f) {
            // f / complex = f * (1/complex)
            float denom = c.real() * c.real() + c.imag() * c.imag();
            return cuda::std::complex<float>(
                f * c.real() / denom,
                -f * c.imag() / denom // Note the negative for conjugate
            );
          },
          "Right-hand side division operator overload")
      .def(
          "__add__",
          [](const cuda::std::complex<float> &c, float f) {
            return cuda::std::complex<float>(c.real() + f, c.imag());
          },
          "Add operator overload")
      .def(
          "__radd__",
          [](const cuda::std::complex<float> &c, float f) {
            return cuda::std::complex<float>(c.real() + f, c.imag());
          },
          "Right-hand side add operator overload")
      .def(
          "__sub__",
          [](const cuda::std::complex<float> &c, float f) {
            return cuda::std::complex<float>(c.real() - f, c.imag());
          },
          "Subtraction operator overload")
      .def(
          "__rsub__",
          [](const cuda::std::complex<float> &c, float f) {
            return cuda::std::complex<float>(f - c.real(), -c.imag());
          },
          "Right-hand side subtraction operator overload")
      .def(
          "rint",
          [](const cuda::std::complex<float> &c) {
            return cuda::std::complex<float>(std::round(c.real()),
                                             std::round(c.imag()));
          },
          "Round to integer operator overload (also used in numpy operations)")
      .def(
          "floor",
          [](const cuda::std::complex<float> &c) {
            return cuda::std::complex<float>(std::floor(c.real()),
                                             std::floor(c.imag()));
          },
          "Floor operator overload (also used in numpy operations)")
      .def(
          "ceil",
          [](const cuda::std::complex<float> &c) {
            return cuda::std::complex<float>(std::ceil(c.real()),
                                             std::ceil(c.imag()));
          },
          "Ceiling operator overload (also used in numpy operations)")
      .def(
          "round",
          [](const cuda::std::complex<float> &c) {
            return cuda::std::complex<float>(std::round(c.real()),
                                             std::round(c.imag()));
          },
          "Round operator overload (also used in numpy operations)");

  m.def(
      "device_cf_vec_to_numpy",
      [](const std::vector<cuda::std::complex<float>> &vec) {
        return asim::cf_vec_to_np_arr(vec);
      },
      "Convert from device complex vector (based on cuda::std::complex) to "
      "complex64 numpy array.");

  m.def(
      "device_cf_vec_from_numpy",
      [](py::array_t<std::complex<float>> array) {
        return asim::np_arr_to_cf_vec(array);
      },
      "Convert from complex64 numpy array to device complex vector (based on "
      "cuda::std::complex).");

  m.def(
      "int3_vec_to_numpy",
      [](const std::vector<int3> &input) {
        return asim::vec3_to_np_arr<int32_t, int3>(input);
      },
      "Convert from int3 vector to numpy array of shape Nx3.");

  m.def(
      "numpy_to_int3_vec",
      [](py::array_t<int32_t> input) {
        return asim::np_arr_to_vec3<int32_t, int3>(input);
      },
      "Convert from numpy array of shape Nx3 to int3 vector.");

  m.def(
      "float3_vec_to_numpy",
      [](const std::vector<float3> &input) {
        return asim::vec3_to_np_arr<float, float3>(input);
      },
      "Convert from float3 vector to numpy array of shape Nx3.");

  m.def(
      "numpy_to_float3_vec",
      [](py::array_t<float> input) {
        return asim::np_arr_to_vec3<float, float3>(input);
      },
      "Convert from numpy array of shape Nx3 to float3 vector.");

  m.def(
      "dict_to_string_pair_vec",
      [](const py::dict &d) {
        auto v = std::make_unique<
            std::vector<std::pair<std::string, std::string>>>();
        v->reserve(d.size());
        for (const auto &item : d) {
          v->emplace_back(item.first.cast<std::string>(),
                          item.second.cast<std::string>());
        }
        return v;
      },
      "Convert a Python dictionary to a StringPairVec.");
}
