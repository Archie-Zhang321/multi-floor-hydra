#pragma once

#include <array>
#include <map>
#include <set>
#include <vector>

#include "hydra/common/dsg_types.h"
#include "hydra/common/global_info.h"

namespace hydra {

class FloorTopology {
 public:
  FloorTopology(const MultiFloorConfig& config,
                const std::map<uint32_t, std::string>& label_names,
                const std::map<LayerId, char>& prefixes);

  // Finds semantic connectors and removes their cross-floor passages from the room input.
  SceneGraphLayer::Ptr Prepare(const DynamicSceneGraph& graph);

  // Publishes floor memberships and connector edges after room detection.
  void Update(const SceneGraphLayer& room_places, DynamicSceneGraph& graph);

 private:
  using Cell = std::array<int, 3>;

  struct Observation {
    uint32_t label;
    std::set<Cell> cells;
    BoundingBox bounds;
    std::array<Eigen::Vector3d, 2> ends;
  };

  // Groups connected samples of each semantic class into observed passages.
  void Observe(const DynamicSceneGraph& graph);
  // Reports whether a place or edge intersects the observed interior of a connector.
  bool Crosses(const Observation& observation,
               const Eigen::Vector3d& start,
               const Eigen::Vector3d& end) const;

  MultiFloorConfig config_;
  std::map<uint32_t, std::string> labels_;
  std::vector<Observation> observations_;
  std::map<NodeId, std::set<NodeId>> floor_members_;
  NodeSymbol next_floor_;
  NodeSymbol next_connector_;
};

}  // namespace hydra
