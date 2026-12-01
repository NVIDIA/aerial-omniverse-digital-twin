# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests omniclient messages."""

from aodt.connector.omni_messages import (
    ConnectorMessage,
    ErrorMessage,
    is_async_high_priority_message,
    is_async_low_priority_message,
    is_stage_and_sim_message,
    message_requires_state_transition,
)


def test_is_async_high_priority_message() -> None:
    """Test the is_async_high_priority_message function."""
    # Test high priority messages
    assert is_async_high_priority_message(ConnectorMessage.STOP_SIM_REQUEST)
    assert is_async_high_priority_message(ConnectorMessage.PAUSE_SIM_REQUEST)
    assert is_async_high_priority_message(ConnectorMessage.HEARTBEAT)

    # Test non-high priority messages
    assert not is_async_high_priority_message(
        ConnectorMessage.CALCULATE_ACTIVE_ELEMENT_PATTERNS_REQUEST
    )
    assert not is_async_high_priority_message(ConnectorMessage.ATTACH_WORKER_REQUEST)
    assert not is_async_high_priority_message(ConnectorMessage.UNKNOWN)


def test_is_stage_and_sim_message() -> None:
    """Test the is_stage_and_sim_message function."""
    assert is_stage_and_sim_message(ConnectorMessage.OPEN_SCENE_REQUEST)
    assert is_stage_and_sim_message(ConnectorMessage.MOBILITY_REQUEST)
    assert is_stage_and_sim_message(ConnectorMessage.START_SIM_REQUEST)
    assert not is_stage_and_sim_message(ConnectorMessage.PAUSE_SIM_REQUEST)


def test_is_async_low_priority_message() -> None:
    """Test the is_async_low_priority_message function."""
    # Test low priority messages
    assert is_async_low_priority_message(
        ConnectorMessage.CALCULATE_ACTIVE_ELEMENT_PATTERNS_REQUEST
    )
    assert is_async_low_priority_message(
        ConnectorMessage.CALCULATE_ACTIVE_ELEMENT_PATTERNS_REPLY
    )

    # Test non-low priority messages
    assert not is_async_low_priority_message(ConnectorMessage.STOP_SIM_REQUEST)
    assert not is_async_low_priority_message(ConnectorMessage.ATTACH_WORKER_REPLY)
    assert not is_async_low_priority_message(ConnectorMessage.UNKNOWN)


def test_message_requires_state_transition() -> None:
    """Test cases where the message should require a state transition."""
    assert message_requires_state_transition(ConnectorMessage.ATTACH_WORKER_REQUEST)
    assert message_requires_state_transition(ConnectorMessage.ATTACH_WORKER_REPLY)
    assert message_requires_state_transition(ConnectorMessage.ATTACH_WORKER_DECISION)
    assert message_requires_state_transition(ConnectorMessage.READY_FOR_SIM_CONFIG)
    assert message_requires_state_transition(
        ConnectorMessage.WRITE_DB_AND_ASSETS_REQUEST
    )
    assert message_requires_state_transition(ConnectorMessage.WRITE_DB_AND_ASSETS_REPLY)
    assert message_requires_state_transition(ConnectorMessage.DETACH_WORKER_REQUEST)
    assert message_requires_state_transition(ConnectorMessage.DETACH_WORKER_REPLY)

    assert not message_requires_state_transition(ConnectorMessage.UNKNOWN)
    assert not message_requires_state_transition(ConnectorMessage.HEARTBEAT)
    assert not message_requires_state_transition(ConnectorMessage.START_SIM_REQUEST)


def test_connector_message_to_string() -> None:
    """Test the ConnectorMessage to_string method."""
    assert ConnectorMessage.ATTACH_WORKER_REQUEST.to_string() == "attach_worker_request"
    assert ConnectorMessage.HEARTBEAT.to_string() == "heartbeat"
    assert ConnectorMessage.UNKNOWN.to_string() == "unknown"
    assert (
        ConnectorMessage.CALCULATE_ACTIVE_ELEMENT_PATTERNS_REQUEST.to_string()
        == "calculate_active_element_patterns_request"
    )
    assert ConnectorMessage.READY_FOR_SIM_CONFIG.to_string() == "ready_for_sim_config"


def test_connector_message_from_string() -> None:
    """Test the ConnectorMessage from_string method."""
    assert (
        ConnectorMessage.from_string("attach_worker_request")
        == ConnectorMessage.ATTACH_WORKER_REQUEST
    )
    assert ConnectorMessage.from_string("heartbeat") == ConnectorMessage.HEARTBEAT
    assert ConnectorMessage.from_string("invalid_message") == ConnectorMessage.UNKNOWN
    assert ConnectorMessage.from_string("") == ConnectorMessage.UNKNOWN
    assert ConnectorMessage.from_string("nonsense") == ConnectorMessage.UNKNOWN


def test_connector_message_roundtrip() -> None:
    """Test that conversion works in both directions for all enum values."""
    for msg_type in ConnectorMessage:
        if msg_type != ConnectorMessage.UNKNOWN:
            msg_str = msg_type.to_string()
            msg_enum = ConnectorMessage.from_string(msg_str)
            assert msg_enum == msg_type, f"Round-trip conversion failed for {msg_type}"


def test_error_message_default_instantiation() -> None:
    """Test ErrorMessage instantiation with default values."""
    error_msg = ErrorMessage()

    assert error_msg.sender == ""
    assert error_msg.to == ""
    assert error_msg.error_message == ""
    assert error_msg.error_details == ""
    assert error_msg.severity == "error"


def test_error_message_custom_instantiation() -> None:
    """Test ErrorMessage instantiation with custom values."""
    error_msg = ErrorMessage(
        sender="test_sender",
        to="test_receiver",
        error_message="Test error occurred",
        error_details="Detailed error information",
        severity="warning",
    )

    assert error_msg.sender == "test_sender"
    assert error_msg.to == "test_receiver"
    assert error_msg.error_message == "Test error occurred"
    assert error_msg.error_details == "Detailed error information"
    assert error_msg.severity == "warning"


def test_error_message_get_message_name() -> None:
    """Test ErrorMessage get_message_name method."""
    assert ErrorMessage.get_message_name() == "ERROR_MESSAGE"


def test_error_message_get_message_type() -> None:
    """Test ErrorMessage get_message_type method."""
    assert ErrorMessage.get_message_type() == ConnectorMessage.ERROR_MESSAGE


def test_error_message_severity_levels() -> None:
    """Test ErrorMessage with different severity levels."""
    # Test error severity (default)
    error_msg = ErrorMessage(error_message="Critical error", severity="error")
    assert error_msg.severity == "error"

    # Test warning severity
    warning_msg = ErrorMessage(error_message="Warning message", severity="warning")
    assert warning_msg.severity == "warning"

    # Test info severity
    info_msg = ErrorMessage(error_message="Info message", severity="info")
    assert info_msg.severity == "info"

    # Test custom severity
    custom_msg = ErrorMessage(error_message="Custom message", severity="critical")
    assert custom_msg.severity == "critical"


def test_error_message_with_empty_strings() -> None:
    """Test ErrorMessage with empty string values."""
    error_msg = ErrorMessage(
        sender="", to="", error_message="", error_details="", severity="error"
    )

    assert error_msg.sender == ""
    assert error_msg.to == ""
    assert error_msg.error_message == ""
    assert error_msg.error_details == ""
    assert error_msg.severity == "error"


def test_error_message_inheritance() -> None:
    """Test that ErrorMessage properly inherits from MessageBase."""
    error_msg = ErrorMessage()

    # Test that it has MessageBase attributes
    assert hasattr(error_msg, "sender")
    assert hasattr(error_msg, "to")

    # Test that it has ErrorMessage specific attributes
    assert hasattr(error_msg, "error_message")
    assert hasattr(error_msg, "error_details")
    assert hasattr(error_msg, "severity")

    # Test that it has MessageBase methods
    assert hasattr(ErrorMessage, "get_message_name")
    assert hasattr(ErrorMessage, "get_message_type")
    assert callable(ErrorMessage.get_message_name)
    assert callable(ErrorMessage.get_message_type)


def test_error_message_roundtrip_serialization() -> None:
    """Test ErrorMessage can be used in message type roundtrip conversion."""
    # Test that ERROR_MESSAGE enum value exists and can be converted
    assert ConnectorMessage.ERROR_MESSAGE.to_string() == "error_message"
    assert (
        ConnectorMessage.from_string("error_message") == ConnectorMessage.ERROR_MESSAGE
    )

    # Test roundtrip for ERROR_MESSAGE specifically
    error_str = ConnectorMessage.ERROR_MESSAGE.to_string()
    error_enum = ConnectorMessage.from_string(error_str)
    assert error_enum == ConnectorMessage.ERROR_MESSAGE
