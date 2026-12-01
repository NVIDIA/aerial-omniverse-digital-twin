/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <citygml/citygml.h>
#include <citygml/citymodel.h>
#include <citygml/cityobject.h>
#include <citygml/polygon.h>
#include <citygml/texture.h>
#include <citygml/geometry.h>
#include <citygml/implictgeometry.h>
#include <citygml/vecs.hpp>
#include <citygml/citygmllogger.h>
#include <citygml/texturetargetdefinition.h>
#include <citygml/texturecoordinates.h>

#include <algorithm>
#include <functional>
#include <iostream>
#include <vector>
#include <string>
#include <exception>
#include <memory>
#include <fstream>
#include <filesystem>
#include <map>
#include <unordered_map>
#include <utility>

using namespace pybind11::literals;

class MyCityGMLLogger : public citygml::CityGMLLogger {
public:
  explicit MyCityGMLLogger(citygml::CityGMLLogger::LOGLEVEL level =
                               citygml::CityGMLLogger::LOGLEVEL::LL_ERROR)
      : citygml::CityGMLLogger(level) {}

  virtual void log(citygml::CityGMLLogger::LOGLEVEL level,
                   const std::string &message, const char *file = nullptr,
                   int line = -1) const {
    std::cout << "[CITYGMLLOGGER] " << message << "\n";
  }
};

struct GMLContext {
  pybind11::dict city;

  std::string theme;
  std::string city_srs;
  std::string object_srs;
  std::string srs;
  int currentTags = 0;
  std::filesystem::path current_path;

  int current_lod;
  int max_lod = 100;
  std::vector<double> vertices;
  std::vector<unsigned int> indices;
  std::vector<int> tags;
  std::vector<float> uv;
  std::vector<int> texture_index;
  std::vector<std::filesystem::path> textures;
  std::map<std::string, size_t, std::less<>> polygon_names;

  std::vector<double> polygon_vertices;
  std::vector<double> polygon_uv;
  std::vector<unsigned int> polygon_rings;
  std::vector<unsigned int> polygon_indices;
  std::vector<int> polygon_tags;
  std::vector<int> polygon_texture_index;
  // [begin, end) range in `tags` holding the triangles emitted for each polygon
  std::vector<std::pair<size_t, size_t>> polygon_triangle_range;
  pybind11::dict attributes;

  static constexpr size_t NO_POLYGON = static_cast<size_t>(-1);

  void reset_geometry();
  pybind11::dict package_geometry();
  int index_from_texture(const std::filesystem::path &name);

  bool accept_geometry_lod(int lod);
  size_t register_polygon(const std::string &id);
  int resolve_texture_index(
      const citygml::Polygon &geom_poly,
      std::shared_ptr<const citygml::TextureTargetDefinition>
          &texture_definition);
  void append_triangulated_polygon(const citygml::Polygon &geom_poly,
                                   int texture_idx);
  void append_polygon_rings(
      const citygml::Polygon &geom_poly,
      const std::shared_ptr<const citygml::TextureTargetDefinition>
          &texture_definition,
      int texture_idx);
  void parse_polygon(const citygml::Polygon &geom_poly);

  void citygml_parse_geometry(const citygml::Geometry &geometry);
  void citygml_parse_object(const citygml::CityObject &object);
  void citygml_parse_root_object(const citygml::CityObject &object);
  void citygml_parse_model(const citygml::CityModel &model);
};

void GMLContext::reset_geometry() {
  vertices.clear();
  indices.clear();
  tags.clear();
  uv.clear();
  texture_index.clear();
  textures.clear();
  polygon_vertices.clear();
  polygon_uv.clear();
  polygon_rings.clear();
  polygon_indices.clear();
  polygon_names.clear();
  polygon_tags.clear();
  polygon_texture_index.clear();
  polygon_triangle_range.clear();

  attributes = pybind11::dict{};
  current_lod = -1;
  // Some producers declare srsName only on each feature's
  // gml:boundedBy Envelope, never on the CityModel.
  srs = city_srs.empty() ? object_srs : city_srs;
}

template <typename T>
pybind11::array_t<T> package_vector(const std::vector<T> &v) {
  pybind11::array_t<T> nparray(v.size(), v.data());
  return nparray;
}

template <typename T>
pybind11::array_t<T> package_vector(const std::vector<T> &v, size_t elements) {
  pybind11::array_t<T> nparray({v.size() / elements, elements}, v.data());
  return nparray;
}

int GMLContext::index_from_texture(const std::filesystem::path &name) {
  auto iter = std::ranges::find(textures, name);
  if (iter == textures.end()) {
    int pos = textures.size();
    textures.push_back(name);
    return pos;
  } else {
    return iter - textures.begin();
  }
}

pybind11::dict GMLContext::package_geometry() {
  pybind11::dict structure;
  structure["lod"] = current_lod;
  structure["srs"] = srs;
  structure["attributes"] = attributes;

  structure["vertices"] = package_vector(vertices, 3);
  structure["indices"] = package_vector(indices);

  structure["polygon_vertices"] = package_vector(polygon_vertices, 3);
  structure["polygon_uv"] = package_vector(polygon_uv, 2);
  structure["polygon_rings"] = package_vector(polygon_rings);
  structure["polygon_indices"] = package_vector(polygon_indices);
  structure["polygon_SurfaceTag"] = package_vector(polygon_tags);
  if (!polygon_texture_index.empty()) {
    structure["polygon_texture_index"] = package_vector(polygon_texture_index);
  }

  if (!tags.empty()) {
    structure["SurfaceTag"] = package_vector(tags);
  }
  if (!uv.empty()) {
    structure["uv"] = package_vector(uv, 2);
  }
  if (!texture_index.empty()) {
    structure["texture_index"] = package_vector(texture_index);
  }
  if (!textures.empty()) {
    structure["textures"] = textures;
  }
  return structure;
}

bool GMLContext::accept_geometry_lod(int lod) {
  if (lod > max_lod) {
    return false;
  }
  if (lod > current_lod) {
    reset_geometry();
    current_lod = lod;
    return true;
  }
  return lod == current_lod;
}

size_t GMLContext::register_polygon(const std::string &id) {
  if (auto iter = polygon_names.find(id); iter != polygon_names.end()) {
    size_t existing = iter->second;
    if (int merged = std::max(polygon_tags[existing], currentTags);
        merged != polygon_tags[existing]) {
      polygon_tags[existing] = merged;
      // the geometry for this polygon was already emitted under the previous
      // tag, so retag those triangles to keep SurfaceTag and polygon_SurfaceTag
      // describing the same surface
      auto [begin, end] = polygon_triangle_range[existing];
      for (size_t t = begin; t < end; ++t) {
        tags[t] = merged;
      }
    }
    return NO_POLYGON;
  }
  polygon_names[id] = polygon_tags.size();
  polygon_tags.push_back(currentTags);
  polygon_triangle_range.emplace_back(0, 0);
  return polygon_tags.size() - 1;
}

int GMLContext::resolve_texture_index(
    const citygml::Polygon &geom_poly,
    std::shared_ptr<const citygml::TextureTargetDefinition>
        &texture_definition) {
  int texture_idx = -1;
  if (theme.empty()) {
    return texture_idx;
  }
  texture_definition =
      geom_poly.getTextureTargetDefinitionForTheme(theme, true);
  auto texture = geom_poly.getTextureFor(theme, true);
  if (texture != nullptr) {
    texture_idx = index_from_texture(current_path / texture->getUrl());
  }
  return texture_idx;
}

void GMLContext::append_triangulated_polygon(const citygml::Polygon &geom_poly,
                                             int texture_idx) {
  const auto &geom_vertices = geom_poly.getVertices();
  const auto &geom_indices = geom_poly.getIndices();
  unsigned int offset = vertices.size() / 3;

  for (auto v : geom_vertices) {
    vertices.push_back(v.x);
    vertices.push_back(v.y);
    vertices.push_back(v.z);
  }

  for (size_t j = 0; j < geom_indices.size(); j += 3) {
    indices.push_back(offset + geom_indices[j + 0]);
    indices.push_back(offset + geom_indices[j + 1]);
    indices.push_back(offset + geom_indices[j + 2]);
    tags.push_back(currentTags);
  }

  if (theme.empty()) {
    return;
  }

  const auto &geom_uv = geom_poly.getTexCoordsForTheme(theme, true);
  uv.resize(vertices.size() / 3 * 2);
  // -1 marks "no texture"; leaving new slots at 0 would bind them to texture 0
  texture_index.resize(vertices.size() / 3, -1);
  for (size_t j = 0; j < geom_uv.size(); ++j) {
    uv[2 * (offset + j) + 0] = geom_uv[j].x;
    uv[2 * (offset + j) + 1] = geom_uv[j].y;
    texture_index[offset + j] = texture_idx;
  }
}

void GMLContext::append_polygon_rings(
    const citygml::Polygon &geom_poly,
    const std::shared_ptr<const citygml::TextureTargetDefinition>
        &texture_definition,
    int texture_idx) {
  auto append_ring_uv = [&](const std::string &ring_id) -> bool {
    if (!texture_definition)
      return false;
    const auto coords = texture_definition->getTextureCoordinatesForID(ring_id);
    if (!coords)
      return false;
    const auto &ring_coords = coords->getCoords();
    for (size_t ci = 0; ci + 1 < ring_coords.size(); ++ci) {
      auto c = ring_coords[ci];
      polygon_uv.push_back(c.x);
      polygon_uv.push_back(c.y);
    }
    return true;
  };

  auto append_ring = [&](const auto &ring, bool is_exterior) {
    if (is_exterior) {
      polygon_indices.push_back(polygon_rings.size());
    }
    polygon_rings.push_back(polygon_vertices.size() / 3);

    if (is_exterior) {
      // ensure vertex, uv and texture index arrays are in "sync"
      polygon_uv.resize(polygon_vertices.size() / 3 * 2, 0);
      polygon_texture_index.resize(polygon_vertices.size() / 3, -1);
    }

    const auto &ring_vertices = ring->getVertices();
    for (size_t vi = 0; vi + 1 < ring_vertices.size(); ++vi) {
      auto v = ring_vertices[vi];
      polygon_vertices.push_back(v.x);
      polygon_vertices.push_back(v.y);
      polygon_vertices.push_back(v.z);
    }

    const auto had_uv = append_ring_uv(ring->getId());
    polygon_uv.resize(polygon_vertices.size() / 3 * 2, 0);
    polygon_texture_index.resize(polygon_vertices.size() / 3,
                                 had_uv ? texture_idx : -1);
  };

  if (const auto &exterior = geom_poly.exteriorRing()) {
    append_ring(exterior, true);
    for (const auto &interior : geom_poly.interiorRings()) {
      append_ring(interior, false);
    }
  }
}

void GMLContext::parse_polygon(const citygml::Polygon &geom_poly) {
  size_t polygon_index = register_polygon(geom_poly.getId());
  if (polygon_index == NO_POLYGON) {
    return;
  }

  std::shared_ptr<const citygml::TextureTargetDefinition> texture_definition;
  int texture_idx = resolve_texture_index(geom_poly, texture_definition);

  size_t triangles_begin = tags.size();
  append_triangulated_polygon(geom_poly, texture_idx);
  polygon_triangle_range[polygon_index] = {triangles_begin, tags.size()};

  append_polygon_rings(geom_poly, texture_definition, texture_idx);
}

void GMLContext::citygml_parse_geometry(const citygml::Geometry &geometry) {
  if (!accept_geometry_lod(geometry.getLOD())) {
    return;
  }
  if (!geometry.getSRSName().empty()) {
    srs = geometry.getSRSName();
  }

  for (int i = 0; i < geometry.getPolygonsCount(); i++) {
    parse_polygon(*geometry.getPolygon(i));
  }

  for (int i = 0; i < geometry.getGeometriesCount(); i++) {
    citygml_parse_geometry(geometry.getGeometry(i));
  }
}

enum SurfaceSemanticType : int {
  GenericCityObject = 0,
  Building,
  Room,
  BuildingInstallation,
  BuildingFurniture,
  Door,
  Window,
  CityFurniture,
  Track,
  Road,
  Railway,
  Square,
  PlantCover,
  SolitaryVegetationObject,
  WaterBody,
  ReliefFeature,
  ReliefComponent,
  TINRelief,
  MassPointRelief,
  BreaklineRelief,
  RasterRelief,
  LandUse,
  Tunnel,
  Bridge,
  BridgeConstructionElement,
  BridgeInstallation,
  BridgePart,
  BuildingPart,
  WallSurface,
  RoofSurface,
  GroundSurface,
  ClosureSurface,
  FloorSurface,
  InteriorWallSurface,
  CeilingSurface,
  CityObjectGroup,
  OuterCeilingSurface,
  OuterFloorSurface
};

int citygml2tag(citygml::CityObject::CityObjectsType value) {
  using COT = citygml::CityObject::CityObjectsType;
  static const std::unordered_map<COT, int> kTagByType = {
      {COT::COT_GenericCityObject, GenericCityObject},
      {COT::COT_Building, Building},
      {COT::COT_Room, Room},
      {COT::COT_BuildingInstallation, BuildingInstallation},
      {COT::COT_BuildingFurniture, BuildingFurniture},
      {COT::COT_Door, Door},
      {COT::COT_Window, Window},
      {COT::COT_CityFurniture, CityFurniture},
      {COT::COT_Track, Track},
      {COT::COT_Road, Road},
      {COT::COT_Railway, Railway},
      {COT::COT_Square, Square},
      {COT::COT_PlantCover, PlantCover},
      {COT::COT_SolitaryVegetationObject, SolitaryVegetationObject},
      {COT::COT_WaterBody, WaterBody},
      {COT::COT_ReliefFeature, ReliefFeature},
      {COT::COT_ReliefComponent, ReliefComponent},
      {COT::COT_TINRelief, TINRelief},
      {COT::COT_MassPointRelief, MassPointRelief},
      {COT::COT_BreaklineRelief, BreaklineRelief},
      {COT::COT_RasterRelief, RasterRelief},
      {COT::COT_LandUse, LandUse},
      {COT::COT_Tunnel, Tunnel},
      {COT::COT_Bridge, Bridge},
      {COT::COT_BridgeConstructionElement, BridgeConstructionElement},
      {COT::COT_BridgeInstallation, BridgeInstallation},
      {COT::COT_BridgePart, BridgePart},
      {COT::COT_BuildingPart, BuildingPart},
      {COT::COT_WallSurface, WallSurface},
      {COT::COT_RoofSurface, RoofSurface},
      {COT::COT_GroundSurface, GroundSurface},
      {COT::COT_ClosureSurface, ClosureSurface},
      {COT::COT_FloorSurface, FloorSurface},
      {COT::COT_InteriorWallSurface, InteriorWallSurface},
      {COT::COT_CeilingSurface, CeilingSurface},
      {COT::COT_CityObjectGroup, CityObjectGroup},
      {COT::COT_OuterCeilingSurface, OuterCeilingSurface},
      {COT::COT_OuterFloorSurface, OuterFloorSurface},
  };
  auto iter = kTagByType.find(value);
  return iter != kTagByType.end() ? iter->second : GenericCityObject;
}

void GMLContext::citygml_parse_root_object(const citygml::CityObject &object) {
  object_srs = object.getEnvelope().srsName();
  srs = city_srs.empty() ? object_srs : city_srs;
  citygml_parse_object(object);
  auto structure = package_geometry();
  currentTags = citygml2tag(object.getType());
  structure["kind"] = currentTags;
  city[object.getId().c_str()] = structure;
  reset_geometry();
}

void GMLContext::citygml_parse_object(const citygml::CityObject &object) {
  int tags = citygml2tag(object.getType());
  int prev = currentTags;
  currentTags = tags;

  for (int i = 0; i < object.getGeometriesCount(); i++) {
    auto &geometry = object.getGeometry(i);
    citygml_parse_geometry(geometry);
  }

  // descend into children and collect data
  for (int i = 0; i < object.getChildCityObjectsCount(); i++) {
    auto &child = object.getChildCityObject(i);
    citygml_parse_object(child);
  }

  for (auto const &[key, value] : object.getAttributes()) {
    auto attribute_type = value.getType();
    if (attribute_type == citygml::AttributeType::Integer) {
      attributes[key.c_str()] = value.asInteger();
    } else if (attribute_type == citygml::AttributeType::Double) {
      attributes[key.c_str()] = value.asDouble();
    } else {
      attributes[key.c_str()] = value.asString();
    }
  }

  currentTags = prev;
}

void GMLContext::citygml_parse_model(const citygml::CityModel &model) {
  if (!model.themes().empty()) {
    theme = model.themes()[0];
  }
  city_srs = model.getSRSName();
  if (city_srs.empty()) {
    city_srs = model.getEnvelope().srsName();
  }
  srs = city_srs;

  for (int i = 0; i < model.getNumRootCityObjects(); i++) {
    auto &object = model.getRootCityObject(i);
    citygml_parse_root_object(object);
  }
}

PYBIND11_MODULE(pycitygml, m) {
  m.doc() = "citygml loader";

  m.def(
      "load_city_gml_non_triangulated",
      [](const std::filesystem::path &filename) {
        std::ifstream file(filename);
        if (!file.good()) {
          throw std::runtime_error("failed to open " + filename.string());
        }

        GMLContext gml;

        gml.current_path = filename.parent_path();

        citygml::ParserParams params;
        std::shared_ptr<MyCityGMLLogger> logger =
            std::make_shared<MyCityGMLLogger>(
                citygml::CityGMLLogger::LOGLEVEL::LL_ERROR);
        std::shared_ptr<const citygml::CityModel> city =
            citygml::load(file, params, nullptr, logger);
        if (city == nullptr) {
          throw std::runtime_error("failed to parse " + filename.string());
        }

        auto themes = city->themes();
        if (!themes.empty())
          gml.theme = themes[0];

        gml.citygml_parse_model(*city);

        return gml.city;
      },
      "parse citygml file into dictionary");

  pybind11::enum_<SurfaceSemanticType>(m, "SurfaceSemanticType")
      .value("GenericCityObject", SurfaceSemanticType::GenericCityObject)
      .value("Building", SurfaceSemanticType::Building)
      .value("Room", SurfaceSemanticType::Room)
      .value("BuildingInstallation", SurfaceSemanticType::BuildingInstallation)
      .value("BuildingFurniture", SurfaceSemanticType::BuildingFurniture)
      .value("Door", SurfaceSemanticType::Door)
      .value("Window", SurfaceSemanticType::Window)
      .value("CityFurniture", SurfaceSemanticType::CityFurniture)
      .value("Track", SurfaceSemanticType::Track)
      .value("Road", SurfaceSemanticType::Road)
      .value("Railway", SurfaceSemanticType::Railway)
      .value("Square", SurfaceSemanticType::Square)
      .value("PlantCover", SurfaceSemanticType::PlantCover)
      .value("SolitaryVegetationObject",
             SurfaceSemanticType::SolitaryVegetationObject)
      .value("WaterBody", SurfaceSemanticType::WaterBody)
      .value("ReliefFeature", SurfaceSemanticType::ReliefFeature)
      .value("ReliefComponent", SurfaceSemanticType::ReliefComponent)
      .value("TINRelief", SurfaceSemanticType::TINRelief)
      .value("MassPointRelief", SurfaceSemanticType::MassPointRelief)
      .value("BreaklineRelief", SurfaceSemanticType::BreaklineRelief)
      .value("RasterRelief", SurfaceSemanticType::RasterRelief)
      .value("LandUse", SurfaceSemanticType::LandUse)
      .value("Tunnel", SurfaceSemanticType::Tunnel)
      .value("Bridge", SurfaceSemanticType::Bridge)
      .value("BridgeConstructionElement",
             SurfaceSemanticType::BridgeConstructionElement)
      .value("BridgeInstallation", SurfaceSemanticType::BridgeInstallation)
      .value("BridgePart", SurfaceSemanticType::BridgePart)
      .value("BuildingPart", SurfaceSemanticType::BuildingPart)
      .value("WallSurface", SurfaceSemanticType::WallSurface)
      .value("RoofSurface", SurfaceSemanticType::RoofSurface)
      .value("GroundSurface", SurfaceSemanticType::GroundSurface)
      .value("ClosureSurface", SurfaceSemanticType::ClosureSurface)
      .value("FloorSurface", SurfaceSemanticType::FloorSurface)
      .value("InteriorWallSurface", SurfaceSemanticType::InteriorWallSurface)
      .value("CeilingSurface", SurfaceSemanticType::CeilingSurface)
      .value("CityObjectGroup", SurfaceSemanticType::CityObjectGroup)
      .value("OuterCeilingSurface", SurfaceSemanticType::OuterCeilingSurface)
      .value("OuterFloorSurface", SurfaceSemanticType::OuterFloorSurface)
      .export_values();
}