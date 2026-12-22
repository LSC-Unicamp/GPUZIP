/**
 * Host test of UniformCheckpointing: no GPU. The CUDA headers are included for the types of
 * GPUZIP's structs only; nothing is linked against CUDA.
 *
 *   test_uniform_schedule schedule   the action stream, the symbolic replay, the count, Reset()
 *   test_uniform_schedule one_step   steps = 1 must be refused (the run stops with a message)
 *
 * schedule:
 *   - the action stream must be, action by action, that of `reference` below
 *     (plain loops over a list of checkpoints, not the class's state machine), then TERMINATE (time step -1), also on every later call;
 *   - a symbolic replay of the stream: the forward field is "the field after
 *     FORWARD 1 .. last" or broken; every adjoint step must run once, from steps-1 down to 0, on the
 *     field of its own time step; a RESTORE must find its checkpoint on the stack, and frees every
 *     checkpoint above it (the host pool is a LIFO stack);
 *   - GetNumberOfCheckpoints() must be the number of SAVEs, all of them before the first RESTORE;
 *   - Reset() after the count changes (17 -> 16 -> 17 on 3751 steps), a second Reset() with the same
 *     count, and a Reset() in the middle of a schedule must give the stream of a fresh object.
 * Cases: every steps from 2 to 200 with every snaps from 1 to steps, and 24/4, 751/75, 1501/20,
 * 3001/156, 3751/149 (sizes of real runs).
 * Built with AddressSanitizer when the compiler supports it, else with libstdc++'s bounds checks
 * (_GLIBCXX_ASSERTIONS; tests/CMakeLists.txt).
 */
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>  // cudaStream_t in common/structs.h

#include "checkpointing/uniform/UniformCheckpointing.cpp"

typedef std::vector<std::pair<int, ActionType>> Stream;

/// The reference schedule, written as plain loops over the list of checkpoints.
static Stream reference(int steps, int snaps, int *nchk) {
  const int cadence = steps / snaps + 1;
  std::vector<int> chk;
  for (int x = 0; x < steps - 1; x += cadence) chk.push_back(x);
  Stream out;
  for (int ts = 0; ts < steps; ts++) {
    if (ts > 0) out.push_back({ts, ACTION_FORWARD});
    for (int c : chk)
      if (c == ts) out.push_back({ts, ACTION_SAVE});
  }
  int field = steps - 1;
  for (int t = steps - 1; t >= 0; t--) {
    if (field != t) {
      int c = -1;
      for (int x : chk)
        if (x <= t && x > c) c = x;
      out.push_back({c, ACTION_RESTORE});
      for (int s = c + 1; s <= t; s++) out.push_back({s, ACTION_FORWARD});
      field = t;
    }
    out.push_back({t, ACTION_BACKWARD});
  }
  *nchk = (int)chk.size();
  return out;
}

/// The class's stream up to TERMINATE (excluded). Fails if it does not terminate.
static bool run(Checkpointing &c, Stream &out, int limit) {
  out.clear();
  for (int i = 0; i < limit; i++) {
    Action a = c.GetAction();
    if (a.actionType == ACTION_TERMINATE) {
      if (a.ts != -1) return false;
      for (int j = 0; j < 3; j++) {  // stays terminated
        Action b = c.GetAction();
        if (b.actionType != ACTION_TERMINATE || b.ts != -1) return false;
      }
      return true;
    }
    if (a.actionType == ACTION_ERROR) return false;
    out.push_back({a.ts, a.actionType});
  }
  return false;
}

/// Symbolic replay; returns an empty string if the schedule is right, else the first error.
static std::string replay(const Stream &s, int steps, int *saves_before_restore, int *saves) {
  struct Field { bool ok; int last; };
  Field f = {true, 0};                // the initial condition: no forward step applied
  std::map<int, Field> stack;         // checkpoints on the host stack, by time step
  int expect = steps - 1;             // the next adjoint step
  bool restored = false;
  *saves_before_restore = *saves = 0;
  char msg[160];
  for (size_t i = 0; i < s.size(); i++) {
    const int t = s[i].first;
    switch (s[i].second) {
    case ACTION_FORWARD:
      f = {f.ok && t == f.last + 1, t};
      break;
    case ACTION_SAVE:
      if (stack.count(t) || (!stack.empty() && stack.rbegin()->first > t)) {
        snprintf(msg, sizeof msg, "action %zu: SAVE %d not on top of the stack", i, t);
        return msg;
      }
      stack[t] = f;
      ++*saves;
      if (!restored) ++*saves_before_restore;
      break;
    case ACTION_RESTORE:
      if (!stack.count(t)) {
        snprintf(msg, sizeof msg, "action %zu: RESTORE %d of a checkpoint not on the stack", i, t);
        return msg;
      }
      f = stack[t];
      stack.erase(stack.upper_bound(t), stack.end());  // LIFO: the ones above are freed
      restored = true;
      break;
    case ACTION_BACKWARD:
      if (t != expect) {
        snprintf(msg, sizeof msg, "action %zu: BACKWARD %d, expected %d", i, t, expect);
        return msg;
      }
      if (!f.ok || f.last != t) {
        snprintf(msg, sizeof msg, "action %zu: BACKWARD %d on a wrong forward field", i, t);
        return msg;
      }
      expect--;
      break;
    default:
      snprintf(msg, sizeof msg, "action %zu: unexpected action %d", i, (int)s[i].second);
      return msg;
    }
  }
  if (expect != -1) {
    snprintf(msg, sizeof msg, "adjoint steps %d .. 0 missing", expect);
    return msg;
  }
  return "";
}

/// Exposes the count, as an automatic count would change it between shots.
struct Settable : UniformCheckpointing {
  using UniformCheckpointing::UniformCheckpointing;
  void SetSnaps(int s) { snaps = s; }
};

static int check_case(int steps, int snaps) {
  UniformCheckpointing u(steps, snaps);
  u.Reset();
  Stream got;
  int k = 0;
  const Stream want = reference(steps, snaps, &k);
  if (!run(u, got, (int)want.size() + 10)) {
    printf("steps %d snaps %d: no TERMINATE (time step -1) after the schedule\n", steps, snaps);
    return 1;
  }
  if (got != want) {
    size_t i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i]) i++;
    printf("steps %d snaps %d: differs from uniform_trace.py at action %zu (%zu actions, %zu expected)\n",
           steps, snaps, i, got.size(), want.size());
    return 1;
  }
  int before = 0, saves = 0;
  const std::string err = replay(got, steps, &before, &saves);
  if (!err.empty()) {
    printf("steps %d snaps %d: %s\n", steps, snaps, err.c_str());
    return 1;
  }
  if (u.GetNumberOfCheckpoints() != k || saves != k || before != k || k > snaps) {
    printf("steps %d snaps %d: GetNumberOfCheckpoints %d, saves %d (%d before the first restore), "
           "expected %d <= snaps\n", steps, snaps, u.GetNumberOfCheckpoints(), saves, before, k);
    return 1;
  }
  return 0;
}

static int check_reset() {
  int bad = 0;
  const int steps = 3751;
  Stream fresh16, fresh17, got;
  { UniformCheckpointing u(steps, 16); u.Reset(); run(u, fresh16, 1 << 24); }
  { UniformCheckpointing u(steps, 17); u.Reset(); run(u, fresh17, 1 << 24); }
  Settable s(steps, 17);
  const int counts[] = {17, 16, 17, 17};
  for (int c : counts) {
    s.SetSnaps(c);
    s.Reset();
    if (!run(s, got, 1 << 24) || got != (c == 16 ? fresh16 : fresh17) ||
        s.GetNumberOfCheckpoints() != (c == 16 ? 16 : 17)) {
      printf("Reset() with snaps %d after other counts: not the stream of a fresh object\n", c);
      bad++;
    }
  }
  // a Reset() in the middle of a schedule
  for (int i = 0; i < 5000; i++) s.GetAction();
  s.Reset();
  if (!run(s, got, 1 << 24) || got != fresh17) {
    printf("Reset() in the middle of a schedule: not the stream of a fresh object\n");
    bad++;
  }
  return bad;
}

int main(int argc, char **argv) {
  GPUZIPLogger::SetLevel(GPUZIPLogger::WARN);
  const std::string mode = argc > 1 ? argv[1] : "schedule";
  if (mode == "one_step") {
    UniformCheckpointing u(1, 1);  // must stop the run
    printf("the run completed although steps = 1\n");
    return 1;
  }
  if (mode != "schedule") {
    printf("unknown test %s\n", mode.c_str());
    return 1;
  }
  int bad = 0, cases = 0;
  for (int steps = 2; steps <= 200; steps++)
    for (int snaps = 1; snaps <= steps; snaps++, cases++)
      bad += check_case(steps, snaps);
  const int big[][2] = {{24, 4}, {751, 75}, {1501, 20}, {3001, 156}, {3751, 149}};
  for (auto &b : big) {
    bad += check_case(b[0], b[1]);
    cases++;
  }
  bad += check_reset();
  printf("%d schedules checked against the reference and replayed, plus the Reset() checks: %d failures\n",
         cases, bad);
  return bad ? 1 : 0;
}
