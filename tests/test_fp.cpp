#include "addtree.hpp"
#include "basics.hpp"
#include "box.hpp"
#include "tree.hpp"
#include "fp.hpp"

using namespace veritas;

int test_fp() {
    FpMap map;

    map.add(0, 1.0);
    map.add(0, 8.0);
    map.add(0, 4.0);

    map.finalize();

    // transform FloatT -> FpT
    bool result = true
        && map.transform(0, 0.0) == 0
        && map.transform(0, 1.0) == 1
        && map.transform(0, 1.5) == 1
        && map.transform(0, 4.0) == 2
        && map.transform(0, 6.0) == 2
        && map.transform(0, 8.0) == 3
        && map.transform(0, 9.0) == 3
        ;

    // itransform FpT -> FloatT
    result = result
        && map.itransform(0, 1) == 1.0
        && map.itransform(0, 2) == 4.0
        && map.itransform(0, 3) == 8.0
        ;

    //map.print();

    std::cout << "test_fp " << result << std::endl;
    return result;
}

int test_fp_interval() {
    FpMap map;
                        // 0
    map.add(0, 1.0);    // 1
    map.add(0, 4.0);    // 2
    map.add(0, 8.0);    // 3
                        // 4
    map.finalize();

    bool result = true
        && map.transform(0, {0.0, 0.9})  == IntervalFp::from_hi(1)
        && map.transform(0, {0.0, 1.0})  == IntervalFp::from_hi(1)
        && map.transform(0, {1.0, 1.1})  == IntervalFp(1, 2)
        && map.transform(0, {-1.0, 3.1}) == IntervalFp::from_hi(2)
        && map.transform(0, {-1.0, 4.0}) == IntervalFp::from_hi(2)
        && map.transform(0, {-1.0, 4.1}) == IntervalFp::from_hi(3)
        && map.transform(0, {0.99, 4.1}) == IntervalFp::from_hi(3)
        && map.transform(0, {1.0, 4.1})  == IntervalFp(1, 3)
        && map.transform(0, {1.1, 4.1})  == IntervalFp(1, 3)
        && map.transform(0, {4.0, 4.1})  == IntervalFp(2, 3)
        && map.transform(0, {4.0, 8.0})  == IntervalFp(2, 3)
        && map.transform(0, {4.0, 8.1})  == IntervalFp::from_lo(2)
        && map.transform(0, {4.1, 8.1})  == IntervalFp::from_lo(2)
        && map.transform(0, {-4.0, 8.1}) == IntervalFp()
        ;

    std::cout << "test_fp_interval " << result << std::endl;
    return result;
}

int test_fp_with_tree1() {
    Tree t(2);
    t.split(t.root(), {1, 4.1});
    t.split(t["l"], {1, 2.1});
    t.split(t["lr"], {1, 8.1});
    t.leaf_value(t["ll"], 0) = 15.124;
    t.leaf_value(t["r"], 0) = 12.22;
    t.leaf_value(t["ll"], 1) = 10.124;
    t.leaf_value(t["r"], 1) = 10.222;

    FpMap map;
    map.add(t);
    map.add(1, 3.245); // add some random additional points
    map.add(1, 10.1241);
    map.finalize();

    TreeFp tcheck(2);
    tcheck.split(tcheck.root(), {1, 3});
    tcheck.split(tcheck["l"], {1, 1});
    tcheck.split(tcheck["lr"], {1, 4});
    tcheck.leaf_value(tcheck["ll"], 0) = 15.124;
    tcheck.leaf_value(tcheck["r"], 0) = 12.22;
    tcheck.leaf_value(tcheck["ll"], 1) = 10.124;
    tcheck.leaf_value(tcheck["r"], 1) = 10.222;

    TreeFp tt = map.transform(t);

    map.print();

    std::cout << t << std::endl;
    std::cout << tt << std::endl;
    std::cout << "\ntcheck\n" << tcheck << std::endl;

    Box::BufT buf;
    Box box(buf);
    BoxFp::BufT buffp;
    BoxFp boxfp(buffp);

    bool result = true;
    result = result && tcheck == tt;

    for (NodeId id : {3, 5, 6, 2}) {
        std::cout << "\nnode " << id << std::endl;
        box.clear();
        t.compute_box(id, box);
        boxfp.clear();
        tt.compute_box(id, boxfp);

        IntervalFp a = buffp[0].interval; // interval for feat_id 1
        IntervalFp b = map.transform(1, buf[0].interval); // interval for feat_id 1

        std::cout << a << "->" << b << "\n";

        Interval c = buf[0].interval;
        Interval d = map.itransform(1, buffp[0].interval);

        std::cout << c << "->" << d << "\n";

        result = result && (a == b) && (c == d);
    }

    std::cout << "test_fp_with_tree1 " << result << std::endl;
    return result;
}

int test_transform_keeps_node_ids() {
    AddTree at(1, AddTreeType::REGR);
    Tree& t = at.add_tree();

    t.split(t[""], {0, 1.0});
    for (auto p : {"l", "r"})
        t.split(t[p], {1, 1.0});
    for (auto p : {"ll", "lr", "rl"})
        t.split(t[p], {2, 1.0});
    for (auto p : {"lll", "lrr", "rlr", "rr"})
        t.leaf_value(t[p], 0) = -1000.0;

    std::cout << t << std::endl;
    
    FpMap m;
    m.add(at);
    m.finalize();
    AddTreeFp atfp = m.transform(at);
    const TreeFp& tfp = atfp[0];

    // The tree is split breadth-first, so a left-first preorder copy would
    // have different node ids. The transformed tree has the same node ids.

    std::cout << atfp[0] << std::endl;

    bool result = tfp.num_nodes() == t.num_nodes();
    for (auto p : {"", "l", "r", "ll", "lr", "rl", "rr",
                   "lll", "llr", "lrl", "lrr", "rll", "rlr"})
        result = result && t[p] == tfp[p];

    std::cout << "test_transform_keeps_node_ids " << result << std::endl;
    return result;
}

int test_fp_rank_overflow() {
    // FpT is an unsigned short: finalize() must reject a feature with more
    // distinct split values than FpT can rank without overflowing, rather
    // than silently truncating ranks in transform().
    FpMap map_ok;
    for (size_t i = 0; i < static_cast<size_t>(Limits<FpT>::max) - 1; ++i)
        map_ok.add(0, static_cast<FloatT>(i));

    bool did_not_throw = true;
    try {
        map_ok.finalize();
    } catch (const std::runtime_error&) {
        did_not_throw = false;
    }

    FpMap map_overflow;
    for (size_t i = 0; i < static_cast<size_t>(Limits<FpT>::max); ++i)
        map_overflow.add(0, static_cast<FloatT>(i));

    bool threw = false;
    try {
        map_overflow.finalize();
    } catch (const std::runtime_error&) {
        threw = true;
    }

    bool result = did_not_throw && threw;

    std::cout << "test_fp_rank_overflow " << result << std::endl;
    return result;
}

// A feature the map never saw (no split, no finite bound) has no splits:
// every value and interval on it is unconstrained, as for a feature added
// without values. A prune box may hold such features, e.g. a derived
// feature that no tree splits on.
int test_fp_unknown_feature() {
    FpMap map;
    map.add(0, 1.0);
    map.add(2, Interval()); // only infinite ends: not added
    map.finalize();

    bool result = true
        && map.transform(1, 5.0) == 0
        && map.transform(2, Interval()) == IntervalFp()
        && map.transform(3, Interval()) == IntervalFp()
        && map.itransform(3, IntervalFp()).lo == Limits<FloatT>::min
        && map.itransform(3, IntervalFp()).hi == Limits<FloatT>::max
        // a known feature without values behaves the same
        && map.transform(0, {-1.0, 0.5}) == IntervalFp::from_hi(1)
        ;

    std::cout << "test_fp_unknown_feature " << result << std::endl;
    return result;
}

int main_fp() {
    int result = 1
        && test_fp()
        && test_fp_interval()
        && test_fp_with_tree1()
        && test_transform_keeps_node_ids()
        && test_fp_rank_overflow()
        && test_fp_unknown_feature()
        ;
    return !result;
}
