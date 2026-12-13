"""Python record and argument adapters for ge_core::risk."""

from ge_advisor.engine._bridge import call

from ge_advisor.engine.model import ItemData


def exit_scenario(item: ItemData, bid: int) -> dict:
    return call("risk.exit_scenario", item, bid)
