#pragma once

#include <stdio.h>
#include <stdlib.h>

#include <map>
#include <string>
#include <vector>

#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>

#include "../Checkpointing.hpp"

#include "../../common/GPUZIPLogger.cpp"

/**
 * @class UniformCheckpointing
 * @brief Implements a checkpointing mechanism using uniform checkpoint spacing.
 * @author Bruno Ortega <brunoteixeira@estudante.ufscar.br>
 * @date Jun 3rd, 2026
 *
 * The schedule follows the action protocol of GPUZIP's Revolve:
 *   - SAVE 0 stores the initial condition; the forward steps are numbered
 *     1 .. steps-1, and FORWARD t advances the field to time step t;
 *   - checkpoints are taken every `cadence` = steps / snaps + 1 steps, at
 *     0, c, 2c, ... below steps-1 (SAVE t right after FORWARD t). That stores
 *     ceil((steps-1) / c) checkpoints, which can be fewer than `snaps`;
 *   - BACKWARD t runs the adjoint step of t on the field after FORWARD 1 .. t,
 *     for t = steps-1 down to 0. The first one runs on the field the forward
 *     sweep left; each later one restores the last checkpoint at or before t,
 *     (t / c) * c, and recomputes FORWARD up to t;
 *   - TERMINATE (time step -1, as TraceCheckpointing) after BACKWARD 0.
 *
 * The checkpoints are computed from the cadence, never stored in a list, so
 * nothing is read out of range, and reset() takes the current `snaps`: a
 * Reset() after the count changes gives the schedule of the new count.
 */
class UniformCheckpointing : public Checkpointing {

private:
  enum Phase { kForward, kAdjoint, kDone };

  Phase phase = kForward; ///< Forward sweep, adjoint sweep, or terminated.
  int cadence = 1;        ///< Steps between two checkpoints.
  int field = 0;          ///< Time step of the forward field after the last action.
  bool saved = false;     ///< Forward sweep: the checkpoint at `field` is saved.
  int target = 0;         ///< Adjoint sweep: the next time step to run BACKWARD on.

  bool isCheckpoint(int t) const { return t % cadence == 0 && t < steps - 1; }

protected:
  /**
   * @brief Starts the schedule again, with the current `snaps`.
   */
  void reset() override {
    cadence = steps / snaps + 1;
    phase = kForward;
    field = 0;
    saved = false;
    target = steps - 1;
  }

  /**
   * @brief The next action of the schedule (see the class description).
   */
  Action getAction() override {
    if (phase == kForward) {
      if (isCheckpoint(field) && !saved) {
        saved = true;
        return Action(field, ACTION_SAVE);
      }
      if (field < steps - 1) {
        field++;
        saved = false;
        return Action(field, ACTION_FORWARD);
      }
      phase = kAdjoint; // the field is that of steps-1: its adjoint step needs no restore
      target = steps - 1;
    }
    if (phase == kAdjoint) {
      if (target < 0) {
        phase = kDone;
      } else if (field == target) {
        return Action(target--, ACTION_BACKWARD);
      } else if (field > target) {
        field = (target / cadence) * cadence;
        return Action(field, ACTION_RESTORE);
      } else {
        field++;
        return Action(field, ACTION_FORWARD);
      }
    }
    return Action(-1, ACTION_TERMINATE);
  }

  /**
   * @brief The number of checkpoints the schedule stores: ceil((steps-1) / cadence),
   * at most `snaps`.
   */
  int getNumberOfCheckpoints() override {
    return (steps - 1 + cadence - 1) / cadence;
  }

public:
  /**
   * @brief Constructor for the UniformCheckpointing class.
   *
   * @param steps The number of time steps (at least 2).
   * @param _snaps The number of checkpoints asked for (at least 1). The
   * schedule stores GetNumberOfCheckpoints() of them, which can be fewer.
   */
  UniformCheckpointing(int steps, int _snaps) : Checkpointing(steps) {
    if (_snaps <= 0) {
      GPUZIPLogger::Error("UniformCheckpointing requires snaps > 0 (got %d).\n", _snaps);
      exit(-1);
    }
    if (steps < 2) {
      GPUZIPLogger::Error("UniformCheckpointing requires at least 2 time steps (got %d).\n", steps);
      exit(-1);
    }
    snaps = _snaps;
    reset();
  }
};
