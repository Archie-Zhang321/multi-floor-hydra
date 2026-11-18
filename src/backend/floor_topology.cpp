#include "floor_topology.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <tuple>

#include "hydra/utils/disjoint_set.h"

namespace hydra {
namespace {

using Cell = std::array<int, 3>;

Cell GetCell(const Eigen::Vector3d& point, double resolution) {
  return {static_cast<int>(std::floor(point.x() / resolution)),
          static_cast<int>(std::floor(point.y() / resolution)),
          static_cast<int>(std::floor(point.z() / resolution))};
}

// Use the bottom of each free-space sphere as an estimate of its supporting surface.
Eigen::Vector3d GetSupport(const SceneGraphNode& node) {
  auto point = node.attributes().position;
  point.z() -= node.attributes<PlaceNodeAttributes>().distance;
  return point;
}

// Finds free space supported near an observed end of a connector.
std::optional<NodeId> FindEntrancePlace(
    const SceneGraphLayer& places,
    const Eigen::Vector3d& end,
    double max_distance,
    double max_vertical_error,
    const std::map<NodeId, NodeId>* floor_by_place = nullptr) {
  std::optional<NodeId> result;
  for (const auto& [id, node] : places.nodes()) {
    if (floor_by_place && !floor_by_place->count(id)) {
      continue;
    }
    const auto support = GetSupport(*node);
    const double error = (support - end).norm();
    if (error < max_distance && std::abs(support.z() - end.z()) < max_vertical_error) {
      max_distance = error;
      result = id;
    }
  }
  return result;
}

DisjointSet FindComponents(const SceneGraphLayer& places) {
  DisjointSet connected(places);
  for (const auto& [key, edge] : places.edges()) {
    connected.doUnion(edge.source, edge.target);
  }
  return connected;
}

void RemoveUnused(DynamicSceneGraph& graph, LayerId layer, const std::set<NodeId>& keep) {
  std::vector<NodeId> stale;
  for (const auto& [id, node] : graph.getLayer(layer).nodes()) {
    if (!keep.count(id)) {
      stale.push_back(id);
    }
  }
  for (const auto id : stale) {
    graph.removeNode(id);
  }
}

}  // namespace

FloorTopology::FloorTopology(const MultiFloorConfig& config,
                             const std::map<uint32_t, std::string>& label_names,
                             const std::map<LayerId, char>& prefixes)
    : config_(config),
      labels_(config.connector_labels),
      next_floor_(prefixes.at(DsgLayers::FLOORS), 0),
      next_connector_(prefixes.at(DsgLayers::CONNECTORS), 0) {
  if (!labels_.empty()) {
    return;
  }

  for (const auto& [id, name] : label_names) {
    auto lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) {
      return std::tolower(ch);
    });
    if (lower == "stairs" || lower == "stairway" || lower == "staircase") {
      labels_.emplace(id, "stairs");
    } else if (lower == "ramp" || lower == "slope") {
      labels_.emplace(id, "ramp");
    }
  }
}

void FloorTopology::Observe(const DynamicSceneGraph& graph) {
  observations_.clear();
  const auto mesh = graph.mesh();
  if (!mesh || labels_.empty()) {
    return;
  }

  // Collect the semantic samples retained by the mesh as well as surface-place
  // associations. Either input can be absent in a dataset configuration.
  std::map<uint32_t, std::map<Cell, std::vector<Eigen::Vector3f>>> samples;
  const auto add_sample = [&](uint32_t label, size_t index) {
    const auto& point = mesh->pos(index);
    if (point.allFinite()) {
      samples[label][GetCell(point.cast<double>(), config_.cluster_resolution_m)]
          .push_back(point);
    }
  };

  std::set<size_t> used;
  if (graph.hasLayer(DsgLayers::MESH_PLACES)) {
    for (const auto& [id, node] : graph.getLayer(DsgLayers::MESH_PLACES).nodes()) {
      const auto* attrs = dynamic_cast<const Place2dNodeAttributes*>(node->getAttributesPtr());
      if (!attrs || !labels_.count(attrs->semantic_label)) {
        continue;
      }
      for (const auto index : attrs->pcl_mesh_connections) {
        if (index < mesh->numVertices() &&
            (!mesh->has_labels || mesh->labels.size() != mesh->numVertices() ||
             !labels_.count(mesh->label(index))) &&
            used.insert(index).second) {
          add_sample(attrs->semantic_label, index);
        }
      }
    }
  }

  // Mesh labels cover regions that the surface-place size filter omits.
  if (mesh->has_labels && mesh->labels.size() == mesh->numVertices()) {
    for (size_t index = 0; index < mesh->numVertices(); ++index) {
      const auto label = mesh->label(index);
      if (labels_.count(label)) {
        add_sample(label, index);
      }
    }
  }

  for (auto& [label, cells] : samples) {
    while (!cells.empty()) {
      Observation observation{};
      observation.label = label;
      std::vector<Cell> pending{cells.begin()->first};
      std::vector<Eigen::Vector3f> points;
      while (!pending.empty()) {
        const auto cell = pending.back();
        pending.pop_back();
        auto found = cells.find(cell);
        if (found == cells.end()) {
          continue;
        }
        observation.cells.insert(cell);
        points.insert(points.end(), found->second.begin(), found->second.end());
        cells.erase(found);
        for (int x = -1; x <= 1; ++x) {
          for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
              const Cell neighbor{cell[0] + x, cell[1] + y, cell[2] + z};
              if (cells.count(neighbor)) {
                pending.push_back(neighbor);
              }
            }
          }
        }
      }

      // A single cell is often an isolated mislabeled patch of mesh.
      if (observation.cells.size() < 2) {
        continue;
      }

      observation.bounds = BoundingBox(points);
      const auto extrema = std::minmax_element(points.begin(), points.end(),
                                               [](const auto& a, const auto& b) {
                                                 return a.z() < b.z();
                                               });
      const float depth = config_.cluster_resolution_m;
      std::array<size_t, 2> counts{};
      for (auto& end : observation.ends) {
        end.setZero();
      }
      for (const auto& point : points) {
        if (point.z() - extrema.first->z() <= depth) {
          observation.ends[0] += point.cast<double>();
          ++counts[0];
        }
        if (extrema.second->z() - point.z() <= depth) {
          observation.ends[1] += point.cast<double>();
          ++counts[1];
        }
      }
      observation.ends[0] /= counts[0];
      observation.ends[1] /= counts[1];
      observations_.push_back(std::move(observation));
    }
  }
}

bool FloorTopology::Crosses(const Observation& observation,
                            const Eigen::Vector3d& start,
                            const Eigen::Vector3d& end) const {
  const double lower = observation.ends[0].z();
  const double upper = observation.ends[1].z();
  if (upper - lower < config_.min_cross_floor_rise_m) {
    return false;
  }

  const double resolution = config_.cluster_resolution_m;
  const Eigen::Vector3d center = observation.bounds.world_P_center.cast<double>();
  const Eigen::Vector3d half_extent =
      observation.bounds.dimensions.cast<double>() / 2.0 +
      Eigen::Vector3d::Constant(resolution);
  if ((start.cwiseMin(end).array() > (center + half_extent).array()).any() ||
      (start.cwiseMax(end).array() < (center - half_extent).array()).any()) {
    return false;
  }

  // Keep the end regions available for room assignment and entrance matching.
  const auto interior = [&](const Eigen::Vector3d& point) {
    if (point.z() <= lower + resolution || point.z() >= upper - resolution) {
      return false;
    }
    auto cell = GetCell(point, resolution);
    return observation.cells.count(cell) ||
           observation.cells.count({cell[0], cell[1], cell[2] + 1}) ||
           observation.cells.count({cell[0], cell[1], cell[2] - 1});
  };
  const size_t steps = std::max(1.0, std::ceil((end - start).norm() / resolution));
  for (size_t step = 0; step <= steps; ++step) {
    const double ratio = static_cast<double>(step) / steps;
    if (interior(start + ratio * (end - start))) {
      return true;
    }
  }

  return false;
}

SceneGraphLayer::Ptr FloorTopology::Prepare(const DynamicSceneGraph& graph) {
  Observe(graph);
  const auto& places = graph.getLayer(DsgLayers::PLACES);
  auto room_places = places.clone([&](const auto& node) {
    const auto* attrs = dynamic_cast<const PlaceNodeAttributes*>(node.getAttributesPtr());
    if (NodeSymbol(node.id).category() != 'p' || !attrs || !attrs->real_place) {
      return false;
    }
    const auto support = GetSupport(node);
    return support.allFinite() &&
           std::none_of(observations_.begin(), observations_.end(), [&](const auto& obs) {
             return Crosses(obs, support, support);
           });
  });

  std::vector<EdgeKey> edges;
  for (const auto& [key, edge] : room_places->edges()) {
    const auto start = GetSupport(room_places->getNode(edge.source));
    const auto end = GetSupport(room_places->getNode(edge.target));
    if (std::any_of(observations_.begin(), observations_.end(), [&](const auto& obs) {
          return Crosses(obs, start, end);
        })) {
      edges.push_back(key);
    }
  }
  for (const auto& edge : edges) {
    room_places->removeEdge(edge.k1, edge.k2);
  }

  for (const auto& observation : observations_) {
    const double lower_z = observation.ends[0].z();
    const double upper_z = observation.ends[1].z();
    const double rise = upper_z - lower_z;
    if (rise < config_.min_cross_floor_rise_m) {
      continue;
    }

    const auto lower = FindEntrancePlace(*room_places,
                                         observation.ends[0],
                                         config_.entrance_radius_m,
                                         rise / 2.0);
    const auto upper = FindEntrancePlace(*room_places,
                                         observation.ends[1],
                                         config_.entrance_radius_m,
                                         rise / 2.0);
    if (!lower || !upper) {
      continue;
    }

    const auto connected = FindComponents(*room_places);
    const auto component = connected.findSet(*lower);
    if (connected.findSet(*upper) != component) {
      continue;
    }

    // GVD edges can bypass the stair through adjoining air. Split only the component
    // that still connects two observed landings across the stair's midpoint height.
    const double split_z = lower_z + rise / 2.0;
    edges.clear();
    for (const auto& [key, edge] : room_places->edges()) {
      if (connected.findSet(edge.source) != component) {
        continue;
      }
      const bool source_is_lower = GetSupport(room_places->getNode(edge.source)).z() < split_z;
      const bool target_is_lower = GetSupport(room_places->getNode(edge.target)).z() < split_z;
      if (source_is_lower != target_is_lower) {
        edges.push_back(key);
      }
    }
    for (const auto& edge : edges) {
      room_places->removeEdge(edge.k1, edge.k2);
    }
  }

  return room_places;
}

void FloorTopology::Update(const SceneGraphLayer& room_places, DynamicSceneGraph& graph) {
  const auto connected = FindComponents(room_places);

  std::map<NodeId, std::set<NodeId>> component_rooms;
  for (const auto& [id, node] : graph.getLayer(DsgLayers::ROOMS).nodes()) {
    if (!node->children().empty()) {
      component_rooms[connected.findSet(*node->children().begin())].insert(id);
    }
  }

  std::map<NodeId, std::set<NodeId>> component_places;
  for (const auto& [id, node] : room_places.nodes()) {
    const auto component = connected.findSet(id);
    if (component_rooms.count(component)) {
      component_places[component].insert(id);
    }
  }

  // Match by place IDs rather than Room IDs, which RoomFinder assigns afresh.
  std::map<NodeId, NodeId> previous_floor;
  for (const auto& [floor, members] : floor_members_) {
    if (graph.hasNode(floor)) {
      for (const auto place : members) {
        previous_floor.emplace(place, floor);
      }
    }
  }
  std::vector<std::tuple<size_t, NodeId, NodeId>> matches;
  for (const auto& [component, members] : component_places) {
    std::map<NodeId, size_t> overlap;
    for (const auto place : members) {
      const auto previous = previous_floor.find(place);
      if (previous != previous_floor.end()) {
        ++overlap[previous->second];
      }
    }
    for (const auto& [floor, count] : overlap) {
      matches.emplace_back(count, floor, component);
    }
  }
  std::sort(matches.rbegin(), matches.rend());

  std::map<NodeId, NodeId> floor_for_component;
  std::set<NodeId> floors;
  for (const auto& [count, floor, component] : matches) {
    if (!floors.count(floor) && floor_for_component.emplace(component, floor).second) {
      floors.insert(floor);
    }
  }
  floor_members_.clear();
  std::map<NodeId, NodeId> floor_by_place;
  for (const auto& [component, rooms] : component_rooms) {
    if (!floor_for_component.count(component)) {
      while (graph.hasNode(next_floor_)) {
        ++next_floor_;
      }
      floor_for_component.emplace(component, next_floor_++);
    }
    const auto floor_id = floor_for_component.at(component);
    floors.insert(floor_id);

    std::vector<Eigen::Vector3f> points;
    const auto& members = component_places.at(component);
    for (const auto place : members) {
      points.push_back(room_places.getNode(place).attributes().position.cast<float>());
      floor_by_place.emplace(place, floor_id);
    }
    auto floor = std::make_unique<FloorNodeAttributes>();
    floor->name = NodeSymbol(floor_id).getLabel();
    floor->bounding_box = BoundingBox(points);
    floor->position = floor->bounding_box.world_P_center.cast<double>();
    graph.addOrUpdateNode(DsgLayers::FLOORS, floor_id, std::move(floor));
    for (const auto room : rooms) {
      graph.insertParentEdge(floor_id, room);
    }
    floor_members_.emplace(floor_id, members);
  }
  RemoveUnused(graph, DsgLayers::FLOORS, floors);

  std::set<NodeId> connectors;
  for (const auto& observation : observations_) {
    const auto center = observation.bounds.world_P_center.cast<double>().eval();
    double distance = std::numeric_limits<double>::infinity();
    std::optional<NodeId> connector_id;
    for (const auto& [id, node] : graph.getLayer(DsgLayers::CONNECTORS).nodes()) {
      const auto& attrs = node->attributes<ConnectorNodeAttributes>();
      const double separation = (attrs.position - center).norm();
      const Eigen::Vector3d half_extent =
          (attrs.bounding_box.dimensions + observation.bounds.dimensions).cast<double>() /
          2.0;
      const bool overlaps =
          ((attrs.position - center).cwiseAbs().array() <=
           half_extent.array() + config_.cluster_resolution_m).all();
      if (!connectors.count(id) && attrs.type == labels_.at(observation.label) &&
          separation < distance && (overlaps || separation < config_.cluster_resolution_m)) {
        connector_id = id;
        distance = separation;
      }
    }
    if (!connector_id) {
      while (graph.hasNode(next_connector_)) {
        ++next_connector_;
      }
      connector_id = next_connector_++;
    }
    connectors.insert(*connector_id);

    auto attrs = std::make_unique<ConnectorNodeAttributes>();
    attrs->name = NodeSymbol(*connector_id).getLabel();
    attrs->position = center;
    attrs->bounding_box = observation.bounds;
    attrs->semantic_label = observation.label;
    attrs->type = labels_.at(observation.label);

    std::map<NodeId, std::unique_ptr<ConnectorEdgeAttributes>> entrances;
    std::set<NodeId> entrance_places;
    const double rise = observation.ends[1].z() - observation.ends[0].z();
    const bool crosses_floors = rise >= config_.min_cross_floor_rise_m;
    const double max_vertical_error =
        crosses_floors ? rise / 2.0 : config_.entrance_radius_m;
    for (const auto& end : observation.ends) {
      const auto place = FindEntrancePlace(room_places,
                                           end,
                                           config_.entrance_radius_m,
                                           max_vertical_error,
                                           &floor_by_place);
      if (!place || !entrance_places.insert(*place).second) {
        continue;
      }
      const auto floor = floor_by_place.at(*place);
      if (!crosses_floors && !entrances.empty() && !entrances.count(floor)) {
        continue;
      }
      auto& edge = entrances[floor];
      if (!edge) {
        edge = std::make_unique<ConnectorEdgeAttributes>();
      }
      edge->entrance_indices.insert(attrs->entrances.size());
      attrs->entrances.push_back(graph.getPosition(*place));
    }

    // A geometric candidate can be published before the first room is found.
    if (attrs->entrances.empty()) {
      attrs->entrances.push_back(observation.ends[0]);
    }
    attrs->cross_floor_confirmed = entrances.size() >= 2;
    graph.addOrUpdateNode(DsgLayers::CONNECTORS, *connector_id, std::move(attrs));

    const auto previous = graph.getNode(*connector_id).TraversalNeighbors();
    for (const auto floor : previous) {
      if (!entrances.count(floor)) {
        graph.removeEdge(floor, *connector_id);
      }
    }
    for (auto& [floor, edge] : entrances) {
      graph.addOrUpdateEdge(floor, *connector_id, std::move(edge));
    }
  }
  RemoveUnused(graph, DsgLayers::CONNECTORS, connectors);
}

}  // namespace hydra
