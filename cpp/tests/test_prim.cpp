// SPDX-License-Identifier: MIT
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <dct8/lexical_arena.hpp>

#include "substrate/substrate.hpp"

namespace {

using namespace v16::prim;
using v16::substrate::compile_arena;

void test_layouts_and_op_table() {
    static_assert(sizeof(prim_node) == 16);
    static_assert(alignof(prim_node) == 16);
    static_assert(sizeof(rep_pair) == 8);
    static_assert(sizeof(local_event) == 20);
    static_assert(PRIM_OP_COUNT == 32u);

    uint32_t term_mask = 0u;
    for (uint8_t code = 0; code < PRIM_OP_COUNT; code += 1u) {
        const auto op = static_cast<prim_op>(code);
        const char* name = prim_op_name(op);
        assert(name != nullptr && name[0] != '\0');
        assert(std::strcmp(name, "invalid_prim_op") != 0);
        if (is_terminator_op(op)) {
            term_mask |= (1u << code);
        }
    }
    const uint32_t expected_terms =
        (1u << static_cast<uint8_t>(prim_op::region_branch)) |
        (1u << static_cast<uint8_t>(prim_op::region_jump)) |
        (1u << static_cast<uint8_t>(prim_op::deopt_continue));
    assert(term_mask == expected_terms);

    size_t visited_bytes = 0;
    const val_rep scalar_reps[11] = {
        val_rep::bool_, val_rep::i8,  val_rep::u8,  val_rep::i16,
        val_rep::u16,   val_rep::i32, val_rep::u32, val_rep::i64,
        val_rep::u64,   val_rep::f32, val_rep::f64,
    };
    for (val_rep r : scalar_reps) {
        assert(is_scalar_rep(r));
        visited_bytes += visit_scalar_rep(r, []<typename T>(std::type_identity<T>) {
            return sizeof(T);
        });
    }
    assert(visited_bytes == (1u + 1u + 1u + 2u + 2u + 4u + 4u + 8u + 8u + 4u + 8u));
    assert(!is_scalar_rep(val_rep::void_));
    assert(!is_scalar_rep(val_rep::obj_ref));
}

void test_all_32_primitives_and_ieee_const_dedup() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 4u);
    graph_builder b(g);
    b.set_block(0u);
    b.set_loc(12u, 42);

    // IEEE-754 +0.0 and -0.0 must NOT collide in const pool; identical values must dedup.
    const auto pos_zero1 = b.constant<double>(0.0);
    const auto pos_zero2 = b.constant<double>(0.0);
    const auto neg_zero  = b.constant<double>(-0.0);
    assert(g.nodes[pos_zero1.id].lhs == g.nodes[pos_zero2.id].lhs);
    assert(g.nodes[pos_zero1.id].lhs != g.nodes[neg_zero.id].lhs);

    const uint64_t limbs[8] = {7ULL, 0, 0, 0, 0, 0, 0, 0};
    const auto acc_c = b.constant_exact(limbs);
    assert(g.nodes[acc_c.id].rep == val_rep::exact_acc);

    const auto c10 = b.constant<int64_t>(10);
    const auto c3  = b.constant<int64_t>(3);
    const auto neg = b.unary<int64_t>(unary_kind::neg, c10, ovf_policy::deopt_on_ovf, 1u);
    const auto sum = b.binary<int64_t>(binary_kind::add, neg, c3, ovf_policy::deopt_on_ovf, 2u);
    const auto fdv = b.divmod_floor<int64_t>(divmod_kind::floor_div, sum, c3, 3u);
    const auto cmp = b.compare<int64_t>(cmp_pred::lt, fdv, c10);
    const auto sel = b.select<int64_t>(cmp, fdv, c10);
    assert(unpack_node_aux_u32(g.nodes[sel.id]) == cmp.id);

    prim_node wide_cond{};
    pack_node_aux_u32(wide_cond, 0x00123456u);
    assert(unpack_node_aux_u32(wide_cond) == 0x00123456u);

    const auto fval = b.cast<double, int64_t>(cast_kind::int_to_float_ieee, sel);
    const auto boxed = b.box<double>(fval);
    const auto unboxed = b.unbox<double>(boxed, 4u);
    assert(g.rep_pairs.size() == 1u);
    assert(g.rep_pairs[0].boxed_id == boxed.id);
    assert(g.rep_pairs[0].unboxed_id == unboxed.id);

    b.depend_watch(99u);
    b.guard_pred(cmp, 5u);
    b.guard_epoch(boxed, 2u, 77u, 6u);

    const auto cs = b.critical_enter(boxed, {}, 0u);
    const auto fld = b.load_field<obj_ref>(boxed, 1u, mem_order::volatile_locked, cs);
    b.store_field<obj_ref>(boxed, 1u, fld, mem_order::volatile_locked, cs);
    const auto elem = b.load_indexed<obj_ref>(boxed, c3, 2u, mem_order::volatile_locked, cs);
    b.store_indexed<obj_ref>(boxed, c3, 2u, elem, mem_order::volatile_locked, cs);
    b.critical_exit(cs);

    const val<any_rep> vslots[2] = {boxed, elem};
    const auto vobj = b.alloc_virt(3u, vslots);
    const auto mat  = b.commit_virt(vobj, 4u, vslots);
    const auto retd = b.retain_ref(mat);
    const auto pin  = b.borrow_pin(retd, boxed);
    b.release_ref(pin);

    const auto dcall = b.call_direct<int64_t>(11u, vslots, 7u);
    const val<any_rep> cargs[1] = {dcall};
    const auto pcall = b.call_frame_pure<double>(0xDEADBEEFULL, pure_call_eff::pure_total, cargs);
    b.safepoint_poll(8u);

    const auto sp = b.span_acquire(boxed, 0u, 8u, 9u);
    const val<any_rep> sins[1] = {sp};
    const auto sk = b.stream_kernel<double>(1u, sins, sp);
    b.span_release(sp);

    // 2-value tuple_ret_abi return via region_jump(PRIM_RETURN_BB).
    const val<any_rep> rvals[2] = {pcall, sk};
    b.emit_return(rvals);

    b.set_block(1u);
    b.deopt_continue(10u, V16_FAULT_CALLEE_EXC);

    assert(!g.oom());
    assert(g.edge_args(0u, 0u).size() == 2u);
    assert(g.edge_args(0u, 0u)[0] == pcall.id);
    assert(g.edge_args(0u, 0u)[1] == sk.id);
}

void test_diamond_join_and_trivial_pruning() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 3u);
    slot_ssa_builder ssa(g, 3u);

    // Entry binds slot 0 (cond_src), slot 1 (x), slot 2 (invariant y).
    ssa.begin_block(0u);
    ssa.set_loc(0u, 10);
    const auto p_flag = ssa.bind_entry_param(0u, val_rep::bool_);
    const auto p_x    = ssa.bind_entry_param(1u, val_rep::i64);
    const auto p_y    = ssa.bind_entry_param(2u, val_rep::i64);
    ssa.emit_branch(val<bool>{p_flag.id}, 1u, 2u);

    // Then block (bb1): x = x + 1; y untouched.
    ssa.begin_block(1u);
    ssa.seal_block(1u);
    ssa.set_loc(4u, 11);
    const auto x1_ld = ssa.read_local(1u, 1u, val_rep::i64);
    const auto one   = ssa.emit().constant<int64_t>(1);
    const auto x1    = ssa.emit().binary<int64_t>(binary_kind::add, val<int64_t>{x1_ld.id}, one);
    ssa.write_local(1u, 1u, x1);
    ssa.emit_jump(3u);

    // Else block (bb2): x = x + 2; y untouched.
    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.set_loc(8u, 13);
    const auto x2_ld = ssa.read_local(2u, 1u, val_rep::i64);
    const auto two   = ssa.emit().constant<int64_t>(2);
    const auto x2    = ssa.emit().binary<int64_t>(binary_kind::add, val<int64_t>{x2_ld.id}, two);
    ssa.write_local(2u, 1u, x2);
    ssa.emit_jump(3u);

    // Join block (bb3): read x (non-trivial join!) and read y (trivial -> pruned to p_y!).
    ssa.begin_block(3u);
    ssa.seal_block(3u);
    ssa.set_loc(12u, 14);
    const auto x_join = ssa.read_local(3u, 1u, val_rep::i64);
    const auto y_join = ssa.read_local(3u, 2u, val_rep::i64);
    const auto res    = ssa.emit().binary<int64_t>(
        binary_kind::add, val<int64_t>{x_join.id}, val<int64_t>{y_join.id});
    const val<any_rep> ret[1] = {res};
    ssa.emit_return(ret);

    assert(ssa.finalize());
    // Only x needs a block parameter on bb3; invariant y must be pruned!
    assert(g.blocks[3u].params.size == 1u);
    const uint32_t x_phi = g.blocks[3u].params.data[0];
    assert(g.nodes[x_join.id].lhs == x_phi);
    assert(g.nodes[y_join.id].lhs == p_y.id);
    assert(g.edge_args(1u, 0u).size() == 1u && g.edge_args(1u, 0u)[0] == x1.id);
    assert(g.edge_args(2u, 0u).size() == 1u && g.edge_args(2u, 0u)[0] == x2.id);
    (void)p_x;
}

void test_nested_unsealed_loops_and_cascade_pruning() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 3u);
    slot_ssa_builder ssa(g, 3u);

    // Slot 0: outer counter i; Slot 1: inner counter j; Slot 2: outer invariant inv.
    ssa.begin_block(0u);
    ssa.set_loc(0u, 20);
    const auto i0   = ssa.bind_entry_param(0u, val_rep::i64);
    const auto j0   = ssa.bind_entry_param(1u, val_rep::i64);
    const auto inv0 = ssa.bind_entry_param(2u, val_rep::i64);
    ssa.emit_jump(1u);

    // Outer loop header bb1 (unsealed while inner loop is built).
    ssa.begin_block(1u);
    ssa.set_loc(4u, 21);
    const auto i_hdr  = ssa.read_local(1u, 0u, val_rep::i64);
    const auto lim    = ssa.emit().constant<int64_t>(10);
    const auto o_cond = ssa.emit().compare<int64_t>(cmp_pred::lt, val<int64_t>{i_hdr.id}, lim);
    ssa.emit_branch(o_cond, 2u, 4u);

    // Inner loop header/body bb2 (also unsealed). Reads inv BEFORE either loop is sealed.
    ssa.begin_block(2u);
    ssa.set_loc(8u, 22);
    const auto j_hdr    = ssa.read_local(2u, 1u, val_rep::i64);
    const auto inv_read = ssa.read_local(2u, 2u, val_rep::i64);
    const auto j_next   = ssa.emit().binary<int64_t>(
        binary_kind::add, val<int64_t>{j_hdr.id}, val<int64_t>{inv_read.id});
    ssa.write_local(2u, 1u, j_next);
    const auto i_cond = ssa.emit().compare<int64_t>(cmp_pred::lt, j_next, lim);
    ssa.emit_branch(i_cond, 2u, 3u);

    // Outer latch bb3: increments i, jumps back to bb1.
    ssa.begin_block(3u);
    ssa.seal_block(3u);
    ssa.set_loc(12u, 23);
    const auto one    = ssa.emit().constant<int64_t>(1);
    const auto i_next = ssa.emit().binary<int64_t>(binary_kind::add, val<int64_t>{i_hdr.id}, one);
    ssa.write_local(3u, 0u, i_next);
    ssa.emit_jump(1u);

    // Seal outer header BEFORE inner header to exercise worklist cascade!
    ssa.seal_block(1u);
    ssa.seal_block(2u);

    // Exit block bb4.
    ssa.begin_block(4u);
    ssa.seal_block(4u);
    ssa.set_loc(16u, 24);
    const auto j_out = ssa.read_local(4u, 1u, val_rep::i64);
    const val<any_rep> ret[1] = {j_out};
    ssa.emit_return(ret);

    assert(ssa.finalize());
    assert((g.blocks[1u].flags & PRIM_BB_LOOP_HDR) != 0u);
    assert((g.blocks[2u].flags & PRIM_BB_LOOP_HDR) != 0u);
    assert(g.nodes[inv_read.id].lhs == inv0.id);
    assert(g.blocks[1u].params.size == 2u);
    assert(g.blocks[2u].params.size == 1u);
    (void)i0;
    (void)j0;
}

void test_local_events_defer_release_and_eval_stack() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 4u);
    slot_ssa_builder ssa(g, 4u);

    // Slots: 0 = arg a (obj_ref), 1 = flag (bool), 2 = cond local, 3 = comp var.
    ssa.begin_block(0u);
    ssa.set_loc(2u, 30);
    const auto arg_a = ssa.bind_entry_param(0u, val_rep::obj_ref);
    const auto flag  = ssa.bind_entry_param(1u, val_rep::bool_);

    // PEP 709 LOAD_FAST_AND_CLEAR on slot 3 (initially unbound -> captures unbound sentinel 0).
    const auto saved_comp = ssa.load_and_clear_local(0u, 3u);
    assert(g.nodes[saved_comp.id].subop == static_cast<uint8_t>(borrow_subop::nullable_local));

    // Python 3.14+ fused STORE_FAST_LOAD_FAST(slot 0, slot 0) with LOCAL_EV_DEFER_RELEASE.
    ssa.set_loc(6u, 31);
    const auto fresh_obj =
        ssa.emit().constant<obj_ref>(obj_ref{0x12340ULL}, borrow_kind::pinned_const);
    ssa.write_local(0u, 0u, fresh_obj, LOCAL_EV_DEFER_RELEASE);
    const auto reloaded_a = ssa.read_local(0u, 0u, val_rep::obj_ref);

    assert(g.local_events.size() == 3u);
    assert(g.local_events[0].op == local_op::load_and_clear);
    assert(g.local_events[0].at_prim_pc == saved_comp.id);
    assert(g.local_events[1].op == local_op::store);
    assert(g.local_events[1].flags == LOCAL_EV_DEFER_RELEASE);
    assert(g.local_events[1].at_prim_pc == reloaded_a.id);
    assert(g.local_events[2].op == local_op::load);
    assert(g.local_events[2].at_prim_pc == reloaded_a.id);

    ssa.emit_branch(val<bool>{flag.id}, 1u, 2u);

    ssa.begin_block(1u);
    ssa.seal_block(1u);
    ssa.set_loc(10u, 32);
    ssa.write_local(1u, 2u, reloaded_a);
    ssa.push_eval(1u, reloaded_a);
    ssa.emit_jump(3u);

    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.set_loc(14u, 33);
    ssa.delete_local(2u, 0u);
    ssa.push_eval(2u, arg_a);
    ssa.emit_jump(3u);

    ssa.begin_block(3u);
    ssa.seal_block(3u);
    ssa.set_loc(18u, 34);
    const auto cond_loc = ssa.read_local(3u, 2u, val_rep::obj_ref);
    const auto popped   = ssa.pop_eval(3u);
    ssa.write_local(3u, 3u, saved_comp);
    const val<any_rep> outs[2] = {cond_loc, popped};
    ssa.emit_return(outs);

    assert(ssa.finalize());
    const uint32_t slot2_phi = g.nodes[cond_loc.id].lhs;
    assert(g.nodes[slot2_phi].subop == static_cast<uint8_t>(const_kind::block_param));
    assert(ssa.eval_depth(3u) == 0u);
}

void test_mixed_rep_join_coerces_scalar_edge() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 2u);
    slot_ssa_builder ssa(g, 2u);

    ssa.begin_block(0u);
    const auto cond = ssa.bind_entry_param(0u, val_rep::bool_);
    const auto obj0 = ssa.bind_entry_param(1u, val_rep::obj_ref);
    ssa.emit_branch(val<bool>{cond.id}, 1u, 2u);

    ssa.begin_block(1u);
    ssa.seal_block(1u);
    const auto i99 = ssa.emit().constant<int64_t>(99);
    ssa.write_local(1u, 1u, i99);
    ssa.emit_jump(3u);

    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.write_local(2u, 1u, obj0);
    ssa.emit_jump(3u);

    ssa.begin_block(3u);
    ssa.seal_block(3u);
    const auto merged = ssa.read_local(3u, 1u, val_rep::obj_ref);
    const val<any_rep> ret[1] = {merged};
    ssa.emit_return(ret);

    assert(ssa.finalize());
    const uint32_t edge_val_1 = g.edge_args(1u, 0u)[0];
    assert(static_cast<prim_op>(g.nodes[edge_val_1].op) == prim_op::box);
    assert(g.nodes[edge_val_1].lhs == i99.id);
    const auto bb1_insts = g.blocks[1u].insts.span();
    assert(bb1_insts.size() >= 2u);
    assert(bb1_insts[bb1_insts.size() - 2u] == edge_val_1);
    assert(static_cast<prim_op>(g.nodes[bb1_insts.back()].op) == prim_op::region_jump);
}

} // namespace

int main() {
    test_layouts_and_op_table();
    test_all_32_primitives_and_ieee_const_dedup();
    test_diamond_join_and_trivial_pruning();
    test_nested_unsealed_loops_and_cascade_pruning();
    test_local_events_defer_release_and_eval_stack();
    test_mixed_rep_join_coerces_scalar_edge();
    std::puts("prim_ir_unit_tests: ALL PASSED");
    return 0;
}
