using DiffEqBase, JumpProcesses
using Test
using StableRNGs
const DJ = JumpProcesses

# test data
minpriority = 2.0^exponent(1e-12)
maxpriority = 2.0^exponent(1e12)
priorities = [1e-13, 0.99 * minpriority, minpriority, 1.01e-4, 1e-4, 5.0, 0.0, 1e10]

mingid = exponent(minpriority)   # = -40
ptog = priority -> DJ.priortogid(priority, mingid)
pt = DJ.PriorityTable(ptog, priorities, minpriority, maxpriority)

#display(priorities)
#display(pt)

# test insert
grpcnt = DJ.numgroups(pt)
push!(priorities, maxpriority * 0.99)
DJ.insert!(pt, length(priorities), priorities[end])
@test grpcnt == DJ.numgroups(pt)
@test pt.groups[end].pids[1] == length(priorities)

push!(priorities, maxpriority * 0.99999)
DJ.insert!(pt, length(priorities), priorities[end])
@test grpcnt == DJ.numgroups(pt)
@test pt.groups[end].pids[2] == length(priorities)

numsmall = length(pt.groups[2].pids)
push!(priorities, minpriority * 0.6)
DJ.insert!(pt, length(priorities), priorities[end])
@test grpcnt == DJ.numgroups(pt)
@test pt.groups[2].pids[end] == length(priorities)

push!(priorities, maxpriority)
DJ.insert!(pt, length(priorities), priorities[end])
@test grpcnt == DJ.numgroups(pt) - 1
@test pt.groups[end].pids[1] == length(priorities)

# test updating
DJ.update!(pt, 5, priorities[5], 2 * priorities[5])   # group 29
priorities[5] *= 2
@test pt.groups[29].numpids == 1
@test pt.groups[30].numpids == 1

DJ.update!(pt, 9, priorities[9], maxpriority * 1.01)
priorities[9] = maxpriority * 1.01
@test pt.groups[end].numpids == 2
@test pt.groups[end - 1].numpids == 1

DJ.update!(pt, 10, priorities[10], 0.0)
priorities[10] = 0.0
@test pt.groups[1].numpids == 2

# test sampling
rng = StableRNG(12345)
cnt = 0
Nsamps = Int(1e7)
for i in 1:Nsamps
    global cnt
    pid = DJ.sample(pt, priorities, rng)
    (pid == 8) && (cnt += 1)
end
@test abs(cnt // Nsamps - 0.008968535978248484) / 0.008968535978248484 < 0.05

##### PRIORITY TIME TABLE TESTS FOR CCNRM
mintime = 0.0;
maxtime = 100.0;
timestep = 1.5 / 16;
times = [2.0, 8.0, 13.0, 15.0, 74.0]

ptt = DJ.PriorityTimeTable(times, mintime, timestep)
@test DJ.getfirst(ptt) == (1, 2.0)
@test ptt.pidtogroup[5] == (0, 0) # Should not store the last one, outside the window.

# Test update
DJ.update!(ptt, 1, times[1], 10 * times[1]) # 2. -> 20., group 2 to group 14
@test ptt.groups[14].numpids == 1
@test DJ.getfirst(ptt) == (2, 8.0)
# Updating beyond the time window should not change the max priority. 
DJ.update!(ptt, 1, times[1], 70.0) # 20. -> 70.
@test ptt.groups[14].numpids == 0
@test ptt.maxtime == 66.0
@test ptt.pidtogroup[1] == (0, 0)

# Test rebuild
for i in 1:4
    DJ.update!(ptt, i, times[i], times[i] + 66.0)
end
@test DJ.getfirst(ptt) === (0, 0) # No more left.

mintime = 66.0;
timestep = 0.75 / 16;
DJ.rebuild!(ptt, mintime, timestep)
@test ptt.groups[11].numpids == 2 # 73.5-74.25
@test ptt.groups[18].numpids == 1
@test ptt.groups[21].numpids == 1
@test ptt.pidtogroup[1] == (0, 0)

# A time equal to the end of the window (maxtime) is outside it, as in `update!`: the
# constructor and `rebuild!` must leave it out of the bins, not put it in a bin past the last.
# Two bins of width 1 from 0.5 make the window [0.5, 2.5).
ptt = DJ.PriorityTimeTable([1.0, 2.5], 0.5, 1.0; binwidthconst = 1, numbinsconst = 2)
@test length(ptt.groups) == 2 && ptt.maxtime == 2.5
@test ptt.pidtogroup == [(1, 1), (0, 0)]
@test DJ.getfirst(ptt) == (1, 1.0)
ptt = DJ.PriorityTimeTable([1.0, 2.5], 0.0, 1.0; binwidthconst = 1, numbinsconst = 2)
DJ.rebuild!(ptt, 0.5, 1.0)
@test ptt.maxtime == 2.5
@test ptt.pidtogroup == [(1, 1), (0, 0)]
@test DJ.getfirst(ptt) == (1, 1.0)
# a window from 2.5 holds it
DJ.update!(ptt, 1, 1.0, 3.0)
DJ.rebuild!(ptt, 2.5, 1.0)
@test DJ.getfirst(ptt) == (2, 2.5)

# A window that holds no time: the search finds nothing
ptt = DJ.PriorityTimeTable([1000.0], 0.0, 1.0)
@test ptt.minbin == 0
@test DJ.getfirst(ptt) == (0, 0)
ptt = DJ.PriorityTimeTable([2.5], 0.5, 1.0; binwidthconst = 1, numbinsconst = 2)
@test ptt.pidtogroup == [(0, 0)]
@test DJ.getfirst(ptt) == (0, 0)

# A window narrower than the spacing of the times at its start rounds to zero width: at 1e16
# the times are 2 apart, and the window is 0.01 wide. It must still hold the time at its
# start, in the first bin, and leave out the next time after it.
t0 = 1.0e16
ptt = DJ.PriorityTimeTable(
    [t0, nextfloat(t0)], t0, 0.01; binwidthconst = 1, numbinsconst = 1)
@test length(ptt.groups) == 1 && ptt.maxtime == nextfloat(t0)
@test ptt.pidtogroup == [(1, 1), (0, 0)]
@test DJ.getfirst(ptt) == (1, t0)
ptt = DJ.PriorityTimeTable(
    [t0, nextfloat(t0)], 0.0, 1.0; binwidthconst = 1, numbinsconst = 1)
@test ptt.pidtogroup == [(0, 0), (0, 0)]
DJ.rebuild!(ptt, t0, 0.01)
@test ptt.maxtime == nextfloat(t0)
@test ptt.pidtogroup == [(1, 1), (0, 0)]
@test DJ.getfirst(ptt) == (1, t0)
# with Float32 times, 0.0625 apart at 1f6
t0 = 1.0f6 + 1
ptt = DJ.PriorityTimeTable([t0], t0, 0.025f0; binwidthconst = 1, numbinsconst = 1)
@test ptt.pidtogroup == [(1, 1)]
@test DJ.getfirst(ptt) == (1, t0)
