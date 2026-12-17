from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402
from pm4py.objects.process_tree.obj import Operator, ProcessTree  # noqa: E402

CONFIRM_ACTS = frozenset({"T02", "T03", "T04", "T05"})
ADVICE_ACTS = frozenset(
    {"T06", "T07-1", "T07-2", "T07-3", "T07-4", "T07-5", "T08", "T09-1", "T09-2", "T09-3", "T09-4", "T10"}
)
END_X_ACTS = frozenset({"T11", "T12", "T13", "T14", "T15"})
END_Y_ACTS = frozenset({"T16", "T17", "T18", "T19", "T20"})


@dataclass(frozen=True)
class TreeComparisonResult:
    target_key: str
    target_label: str
    normative_tree_str: str
    target_tree_str: str
    normative_tree_indented: str
    target_tree_indented: str
    normative_activities: tuple[str, ...]
    target_activities: tuple[str, ...]
    missing_in_target: tuple[str, ...]
    extra_in_target: tuple[str, ...]
    common_subtrees: tuple[str, ...]
    construct_checks: list[dict[str, str]]
    normative_converted_from_pnml: bool


def _op_symbol(op: Operator | None) -> str:
    if op == Operator.SEQUENCE:
        return "->"
    if op == Operator.XOR:
        return "X"
    if op == Operator.PARALLEL:
        return "+"
    if op == Operator.LOOP:
        return "*"
    if op == Operator.OR:
        return "O"
    return str(op)


def format_tree_compact(node: ProcessTree) -> str:
    if node.operator is None:
        return "tau" if node.label is None else str(node.label)
    children_str = ", ".join(format_tree_compact(c) for c in node.children)
    return f"{_op_symbol(node.operator)}({children_str})"


def format_tree_indented(node: ProcessTree, indent: int = 0) -> str:
    pad = "  " * indent
    if node.operator is None:
        lbl = "tau" if node.label is None else str(node.label)
        return f"{pad}{lbl}"
    lines = [f"{pad}{_op_symbol(node.operator)}("]
    for child in node.children:
        lines.append(format_tree_indented(child, indent + 1))
    lines.append(f"{pad})")
    return "\n".join(lines)


def _canonical_expr(node: ProcessTree) -> str:
    """Znormalizowana sygnatura (kolejność dzieci ignorowana dla X, +, O)."""
    if node.operator is None:
        return "tau" if node.label is None else str(node.label)
    parts = [_canonical_expr(c) for c in node.children]
    if node.operator in (Operator.XOR, Operator.PARALLEL, Operator.OR):
        parts = sorted(parts)
    return f"{_op_symbol(node.operator)}({', '.join(parts)})"


def _collect_activities(node: ProcessTree) -> set[str]:
    if node.operator is None:
        return set() if node.label is None else {str(node.label)}
    out: set[str] = set()
    for c in node.children:
        out.update(_collect_activities(c))
    return out


def _collect_nontrivial_subtrees(node: ProcessTree) -> set[str]:
    if node.operator is None:
        return set()
    res = {_canonical_expr(node)}
    for c in node.children:
        res.update(_collect_nontrivial_subtrees(c))
    return res


def _is_optional(node: ProcessTree, activity: str) -> bool:
    if node.operator == Operator.XOR:
        has_tau = any(c.operator is None and c.label is None for c in node.children)
        has_act = any(
            (c.operator is None and c.label == activity)
            or (activity in _collect_activities(c) and c.operator != Operator.XOR)
            for c in node.children
        )
        if has_tau and has_act:
            return True
    if node.operator == Operator.LOOP and len(node.children) >= 2:
        if _is_optional(node.children[0], activity):
            return True
    for c in node.children:
        if _is_optional(c, activity):
            return True
    return False


def _has_activity_in_loop(node: ProcessTree, target_acts: set[str]) -> bool:
    if node.operator == Operator.LOOP and (target_acts & _collect_activities(node)):
        return True
    return any(_has_activity_in_loop(c, target_acts) for c in node.children)


def _parallel_pair_exists(node: ProcessTree, set_a: frozenset[str], set_b: frozenset[str]) -> bool:
    if node.operator == Operator.PARALLEL:
        child_acts = [_collect_activities(c) for c in node.children]
        has_a = any(bool(ca & set_a) for ca in child_acts)
        has_b = any(bool(ca & set_b) for ca in child_acts)
        if has_a and has_b:
            a_idxs = {i for i, ca in enumerate(child_acts) if ca & set_a}
            b_idxs = {i for i, ca in enumerate(child_acts) if ca & set_b}
            if a_idxs != b_idxs:
                return True
    return any(_parallel_pair_exists(c, set_a, set_b) for c in node.children)


def _exclusive_pair_exists(node: ProcessTree, set_a: frozenset[str], set_b: frozenset[str]) -> bool:
    if node.operator == Operator.XOR:
        child_acts = [_collect_activities(c) for c in node.children]
        a_idxs = {i for i, ca in enumerate(child_acts) if ca & set_a}
        b_idxs = {i for i, ca in enumerate(child_acts) if ca & set_b}
        if a_idxs and b_idxs and a_idxs.isdisjoint(b_idxs):
            return True
    return any(_exclusive_pair_exists(c, set_a, set_b) for c in node.children)


def _has_tau_alternative_for(node: ProcessTree, target_acts: frozenset[str]) -> bool:
    if node.operator == Operator.XOR:
        has_tau = any(c.operator is None and c.label is None for c in node.children)
        has_target = any(bool(_collect_activities(c) & target_acts) for c in node.children)
        if has_tau and has_target:
            return True
    return any(_has_tau_alternative_for(c, target_acts) for c in node.children)


def _starts_with_cr(node: ProcessTree) -> str:
    if node.operator == Operator.SEQUENCE and node.children:
        first = node.children[0]
        if first.operator is None and first.label == "CR":
            return "Tak — CR stoi jako pierwszy obowiązkowy krok sekwencji głównej"
        if "CR" in _collect_activities(first):
            return f"Częściowo — CR jest w pierwszym bloku: {format_tree_compact(first)[:80]}"
    if "CR" in _collect_activities(node):
        return "Nie — CR nie jest wyodrębnione jako pierwszy krok głównej sekwencji"
    return "Brak CR w modelu"


def _analyze_constructs(norm_tree: ProcessTree, target_tree: ProcessTree) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []

    def _add(aspect: str, norm_desc: str, target_desc: str) -> None:
        checks.append(
            {
                "konstrukcja": aspect,
                "model_normatywny": norm_desc,
                "model_odkryty": target_desc,
                "status": "zgodne" if norm_desc == target_desc else "różnica",
            }
        )

    _add("Początek procesu (CR)", _starts_with_cr(norm_tree), _starts_with_cr(target_tree))

    def _par_label(t: ProcessTree) -> str:
        return (
            "Tak (równoległe poddrzewa pod '+')"
            if _parallel_pair_exists(t, CONFIRM_ACTS, ADVICE_ACTS)
            else "Nie (brak podziału na gałęzie równoległe '+')"
        )

    _add(
        "Równoległość gałęzi (T02–T05 vs T06–T10)",
        _par_label(norm_tree),
        _par_label(target_tree),
    )

    def _opt_t02(t: ProcessTree) -> str:
        if "T02" not in _collect_activities(t):
            return "Brak T02 w modelu"
        return "Opcjonalne (w bloku X z tau)" if _is_optional(t, "T02") else "Obowiązkowe"

    _add("Kontrola T02", _opt_t02(norm_tree), _opt_t02(target_tree))

    def _loop_lbl(t: ProcessTree, acts: set[str], name: str) -> str:
        present = acts & _collect_activities(t)
        if not present:
            return f"Brak {name} w modelu"
        return "W pętli (*)" if _has_activity_in_loop(t, acts) else "Poza pętlą"

    _add("Poprawki potwierdzenia (T02–T03)", _loop_lbl(norm_tree, {"T03"}, "T03"), _loop_lbl(target_tree, {"T03"}, "T03"))
    _add("Pętla opinii (T06)", _loop_lbl(norm_tree, {"T06"}, "T06"), _loop_lbl(target_tree, {"T06"}, "T06"))
    _add("Pętla poprawek X (T12–T13)", _loop_lbl(norm_tree, {"T13"}, "T13"), _loop_lbl(target_tree, {"T13"}, "T13"))
    _add("Pętla poprawek Y (T17–T18)", _loop_lbl(norm_tree, {"T18"}, "T18"), _loop_lbl(target_tree, {"T18"}, "T18"))

    def _end_choice(t: ProcessTree) -> str:
        acts = _collect_activities(t)
        has_x = bool(acts & END_X_ACTS)
        has_y = bool(acts & END_Y_ACTS)
        if not has_x and not has_y:
            return "Brak zakończeń X i Y w modelu"
        if has_x and has_y:
            if _exclusive_pair_exists(t, END_X_ACTS, END_Y_ACTS):
                tau_opt = " (z możliwością pominięcia tau)" if _has_tau_alternative_for(t, END_X_ACTS | END_Y_ACTS) else ""
                return f"Wyłączny wybór X między zakończeniem X i Y{tau_opt}"
            return "X i Y nie są czysto wyłącznym wyborem"
        only = "X" if has_x else "Y"
        return f"Obecne wyłącznie zakończenie {only}"

    _add("Wybór zakończenia (X vs Y)", _end_choice(norm_tree), _end_choice(target_tree))

    return checks


def try_convert_net_to_tree(net: Any, im: Any, fm: Any) -> ProcessTree | None:
    try:
        return pm4py.convert_to_process_tree(net, im, fm)
    except Exception:
        return None


def compare_with_normative_tree(
    norm_net: Any,
    norm_im: Any,
    norm_fm: Any,
    target_key: str,
    target_label: str,
    target_tree: ProcessTree | None,
    target_net_tuple: tuple[Any, Any, Any],
) -> TreeComparisonResult | None:
    norm_tree = try_convert_net_to_tree(norm_net, norm_im, norm_fm)
    converted_flag = norm_tree is not None
    if norm_tree is None:
        return None

    t_tree = target_tree
    if t_tree is None:
        t_tree = try_convert_net_to_tree(*target_net_tuple)
    if t_tree is None:
        return None

    norm_acts = _collect_activities(norm_tree)
    tgt_acts = _collect_activities(t_tree)

    norm_subs = _collect_nontrivial_subtrees(norm_tree)
    tgt_subs = _collect_nontrivial_subtrees(t_tree)
    common = sorted(norm_subs & tgt_subs, key=lambda s: (-len(s), s))

    return TreeComparisonResult(
        target_key=target_key,
        target_label=target_label,
        normative_tree_str=format_tree_compact(norm_tree),
        target_tree_str=format_tree_compact(t_tree),
        normative_tree_indented=format_tree_indented(norm_tree),
        target_tree_indented=format_tree_indented(t_tree),
        normative_activities=tuple(sorted(norm_acts)),
        target_activities=tuple(sorted(tgt_acts)),
        missing_in_target=tuple(sorted(norm_acts - tgt_acts)),
        extra_in_target=tuple(sorted(tgt_acts - norm_acts)),
        common_subtrees=tuple(common[:15]),
        construct_checks=_analyze_constructs(norm_tree, t_tree),
        normative_converted_from_pnml=converted_flag,
    )