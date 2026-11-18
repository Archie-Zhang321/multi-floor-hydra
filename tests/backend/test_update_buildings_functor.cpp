/* -----------------------------------------------------------------------------
 * Copyright 2022 Massachusetts Institute of Technology.
 * All Rights Reserved
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice,
 *     this list of conditions and the following disclaimer.
 *
 *  2. Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * Research was sponsored by the United States Air Force Research Laboratory and
 * the United States Air Force Artificial Intelligence Accelerator and was
 * accomplished under Cooperative Agreement Number FA8750-19-2-1000. The views
 * and conclusions contained in this document are those of the authors and should
 * not be interpreted as representing the official policies, either expressed or
 * implied, of the United States Air Force or the U.S. Government. The U.S.
 * Government is authorized to reproduce and distribute reprints for Government
 * purposes notwithstanding any copyright notation herein.
 * -------------------------------------------------------------------------- */
#include <gtest/gtest.h>
#include <hydra/backend/update_buildings_functor.h>
#include <hydra/backend/update_rooms_functor.h>

#include "hydra_test/config_guard.h"

#include "hydra_test/shared_dsg_fixture.h"

namespace hydra {

TEST(UpdateRoomsBuildingsFunctor, BuildingUpdate) {
  auto dsg = test::makeSharedDsg();
  auto& graph = *dsg->graph;
  graph.emplaceNode(DsgLayers::BUILDINGS,
                    "B0"_id,
                    std::make_unique<NodeAttributes>(Eigen::Vector3d(1.0, 2.0, 3.0)));

  graph.emplaceNode(DsgLayers::ROOMS,
                    3,
                    std::make_unique<NodeAttributes>(Eigen::Vector3d(-1.0, 0.0, 1.0)));
  graph.emplaceNode(DsgLayers::ROOMS,
                    4,
                    std::make_unique<NodeAttributes>(Eigen::Vector3d(-1.0, 0.0, 1.0)));
  graph.emplaceNode(DsgLayers::ROOMS,
                    5,
                    std::make_unique<NodeAttributes>(Eigen::Vector3d(-1.0, 0.0, 1.0)));

  graph.insertEdge("B0"_id, 3);
  graph.insertEdge("B0"_id, 4);
  graph.insertEdge("B0"_id, 5);

  UpdateInfo::ConstPtr info(new UpdateInfo{nullptr, nullptr, false, 0, {}});
  UpdateBuildingsFunctor functor(UpdateBuildingsFunctor::Config{0});
  const auto unmerged = dsg->graph->clone();
  functor.call(*unmerged, *dsg, info);

  Eigen::Vector3d first_expected(-1.0, 0.0, 1.0);
  Eigen::Vector3d first_result = graph.getPosition("B0"_id);
  EXPECT_NEAR(0.0, (first_expected - first_result).norm(), 1.0e-7);
}

TEST(UpdateRoomsBuildingsFunctor, UpdatesOneStairFromCandidateToTwoFloors) {
  test::ConfigGuard config_guard(false);
  PipelineConfig pipeline;
  pipeline.multi_floor.enabled = true;
  pipeline.label_names.emplace(16u, "Stairs");
  auto& global = GlobalInfo::init(pipeline);
  auto dsg = global.createSharedDsg();
  auto& graph = *dsg->graph;
  const auto mesh = std::make_shared<Mesh>();
  graph.setMesh(mesh);

  const auto add_place = [&](size_t id, double x, double z, double clearance, double y = 0.0) {
    auto attrs = std::make_unique<PlaceNodeAttributes>(clearance, 0);
    attrs->position = Eigen::Vector3d(x, y, z + clearance);
    attrs->last_update_time_ns = id;
    graph.emplaceNode(DsgLayers::PLACES, NodeSymbol('p', id), std::move(attrs));
  };
  const auto link_places = [&](size_t a, size_t b, double clearance) {
    graph.insertEdge(NodeSymbol('p', a), NodeSymbol('p', b),
                     std::make_unique<EdgeAttributes>(clearance));
  };
  const auto add_stair_samples = [&](size_t count) {
    const size_t start = mesh->numVertices();
    mesh->resizeVertices(count * 3);
    for (size_t index = start; index < count * 3; ++index) {
      const float step = static_cast<float>(index / 3) * 0.15f;
      const float y = (static_cast<float>(index % 3) - 1.0f) * 0.2f;
      mesh->setPos(index, Eigen::Vector3f(step, y, step));
      mesh->setLabel(index, 16u);
    }
  };

  for (size_t index = 0; index < 8; ++index) {
    add_place(index, -0.15 - 0.2 * index, 0.0, 0.8 + 0.01 * index);
    if (index) {
      link_places(index - 1, index, 0.65 - 0.04 * index);
    }
  }
  add_stair_samples(4);

  UpdateRoomsFunctor::Config room_config;
  room_config.room_finder.min_room_size = 2;
  room_config.room_finder.min_component_size = 2;
  UpdateRoomsFunctor rooms(room_config);
  UpdateBuildingsFunctor buildings({});
  const auto info = std::make_shared<UpdateInfo>();
  const auto update = [&] {
    rooms.call(graph, *dsg, info);
    buildings.call(graph, *dsg, info);
  };

  update();
  const auto& stairs = graph.getLayer(DsgLayers::CONNECTORS);
  ASSERT_EQ(stairs.numNodes(), 1u);
  ASSERT_EQ(graph.getLayer(DsgLayers::FLOORS).numNodes(), 1u);
  const auto stair = stairs.nodes().begin()->first;
  const auto first_floor = graph.getLayer(DsgLayers::FLOORS).nodes().begin()->first;
  EXPECT_EQ(graph.getNode(stair).TraversalNeighbors(), std::set<NodeId>{first_floor});
  EXPECT_FALSE(graph.getNode(stair).attributes<ConnectorNodeAttributes>().cross_floor_confirmed);

  for (size_t index = 0; index < 8; ++index) {
    add_place(index + 8, 2.55 + 0.2 * index, 2.4, 0.8 + 0.01 * index);
    if (index) {
      link_places(index + 7, index + 8, 0.65 - 0.04 * index);
    }
  }
  for (size_t index = 0; index < 7; ++index) {
    const double step = 0.3 * (index + 1);
    add_place(index + 16, step, step, 0.75);
    link_places(index ? index + 15 : 0, index + 16, 0.5);
  }
  link_places(22, 8, 0.5);
  // A free-space shortcut outside the semantic stair surface must not merge the floors.
  add_place(23, 0.0, 0.0, 0.75, 2.0);
  add_place(24, 2.4, 2.4, 0.75, 2.0);
  link_places(7, 23, 0.55);
  link_places(23, 24, 0.55);
  link_places(24, 15, 0.55);
  add_stair_samples(17);

  update();
  ASSERT_EQ(stairs.numNodes(), 1u);
  ASSERT_TRUE(graph.hasNode(stair));
  ASSERT_EQ(graph.getLayer(DsgLayers::FLOORS).numNodes(), 2u);
  const auto& connector = graph.getNode(stair);
  EXPECT_TRUE(connector.attributes<ConnectorNodeAttributes>().cross_floor_confirmed);
  EXPECT_EQ(connector.TraversalNeighbors().size(), 2u);
  EXPECT_EQ(connector.TraversalNeighbors().count(first_floor), 1u);
  EXPECT_TRUE(connector.parents().empty());
  for (const auto floor : connector.TraversalNeighbors()) {
    EXPECT_EQ(graph.getNode(floor).getParent(), "B0"_id);
  }
  EXPECT_TRUE(graph.hasEdge(NodeSymbol('p', 16), NodeSymbol('p', 17)));
  EXPECT_TRUE(graph.hasEdge(NodeSymbol('p', 23), NodeSymbol('p', 24)));
}

}  // namespace hydra
