# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging

from pxr import Usd, Sdf, Vt, Gf
from .usd_metadata_schema import GIS_METADATA_SCHEMA_DEFINITION

logger = logging.getLogger(__name__)


class UsdMetadataWriter:
    """Write GIS metadata attributes onto a USD prim according to the schema."""
    def __init__(self):
        """
        Initializes the MetadataWriter with a defined schema.
        schema_definition: A list of dictionaries, as defined by GIS_METADATA_SCHEMA_DEFINITION.
        """
        schema_definition = GIS_METADATA_SCHEMA_DEFINITION
        self.schema = {item['name']: item for item in schema_definition}
        self._type_conversion_map = {
            Sdf.ValueTypeNames.String: str,
            Sdf.ValueTypeNames.Token: str, # Input as string, USD handles Token conversion
            Sdf.ValueTypeNames.Int: int,
            Sdf.ValueTypeNames.UInt: int,
            Sdf.ValueTypeNames.Int64: int,
            Sdf.ValueTypeNames.UInt64: int,
            Sdf.ValueTypeNames.Float: float,
            Sdf.ValueTypeNames.Double: float,
            Sdf.ValueTypeNames.Bool: bool,
            # VtArray types
            Sdf.ValueTypeNames.StringArray: Vt.StringArray,
            Sdf.ValueTypeNames.TokenArray: Vt.TokenArray,
            Sdf.ValueTypeNames.IntArray: Vt.IntArray,
            Sdf.ValueTypeNames.DoubleArray: Vt.DoubleArray,
            Sdf.ValueTypeNames.FloatArray: Vt.FloatArray,
        }


    def _convert_value_to_sdf_type(self, value, sdf_type_name_obj):
        """
        Converts a Python value to the target SdfValueType or its Vt equivalent.
        """
        if sdf_type_name_obj in self._type_conversion_map:
            target_type_constructor = self._type_conversion_map[sdf_type_name_obj]
            
            # Handle array types specifically for element-wise conversion if needed
            if sdf_type_name_obj.isArray:
                if not isinstance(value, list):
                    raise TypeError(f"Expected a list for array type {sdf_type_name_obj}, got {type(value).__name__}")
                
                # For VtArrays, ensure elements are of the correct scalar type if possible
                # e.g. Vt.DoubleArray from list of ints/floats
                scalar_type = sdf_type_name_obj.scalarType
                if scalar_type == Sdf.ValueTypeNames.Double:
                    return Vt.DoubleArray([float(x) for x in value])
                if scalar_type == Sdf.ValueTypeNames.Float:
                    return Vt.FloatArray([float(x) for x in value])
                if scalar_type == Sdf.ValueTypeNames.Int:
                    return Vt.IntArray([int(x) for x in value])
                # Fallback for other array types
                return target_type_constructor(value)
            else: # Scalar types
                return target_type_constructor(value)
        return value # Pass through if no specific conversion is mapped (e.g., already a VtValue)


    def validate_and_prepare_metadata(self, metadata_input):
        """
        Validates the input metadata against the schema and prepares it for writing.
        """
        prepared_data = {}
        validation_issues = []

        # Process provided input
        for key, value in metadata_input.items():
            if key not in self.schema:
                logger.debug("Metadata key '%s' is not in the schema; ignoring.", key)
                continue

            schema_field = self.schema[key]
            sdf_type_name = schema_field['type']

            try:
                converted_value = self._convert_value_to_sdf_type(value, sdf_type_name)
                prepared_data[key] = converted_value
            except (TypeError, ValueError) as e:
                validation_issues.append(f"Type error for '{key}': {e}. Expected compatible with {sdf_type_name}.")

        # Check for required fields and apply defaults
        for field_name, schema_field in self.schema.items():
            if field_name not in prepared_data: # Not provided in input
                if schema_field.get('required', False):
                    validation_issues.append(f"Missing required metadata field: '{field_name}'.")
                elif 'default' in schema_field:
                    try:
                        default_value = schema_field['default']
                        sdf_type_name = schema_field['type']
                        converted_default = self._convert_value_to_sdf_type(default_value, sdf_type_name)
                        prepared_data[field_name] = converted_default
                        logger.debug("Using default value for '%s': %s", field_name, default_value)
                    except (TypeError, ValueError) as e:
                         validation_issues.append(f"Type error for default value of '{field_name}': {e}.")


        if validation_issues:
            raise ValueError("Metadata validation failed:\n" + "\n".join(validation_issues))
        
        return prepared_data

    def write_to_layer(self, layer, metadata_to_write):
        """
        Writes the metadata (already validated and type-converted) to the given Sdf.Layer.
        """
        if not isinstance(layer, Sdf.Layer):
            raise TypeError("Expected an Sdf.Layer object for 'layer'.")

        # Get the current customLayerData dictionary (or create empty if none exists)
        custom_layer_data = layer.customLayerData or {}
        
        for key, value in metadata_to_write.items():
            try:
                custom_layer_data[key] = value
            except Exception as e:
                logger.warning(
                    "Error adding metadata '%s' with value '%s' to customLayerData: %s",
                    key, value, e,
                )
        
        # Set the updated customLayerData back to the layer
        try:
            layer.customLayerData = custom_layer_data
            logging.getLogger(__name__).debug("Updated layer.customLayerData with %d entries", len(custom_layer_data))
        except Exception as e:
            logging.getLogger(__name__).warning("Error setting customLayerData on layer: %s", e)
            # This is more critical, so we might want to re-raise

    def write_to_stage_root_layer(self, stage, metadata_input):
        """
        Validates and writes the provided metadata_input to the root layer of the Usd.Stage.
        """
        if not isinstance(stage, Usd.Stage):
            raise TypeError("Expected a Usd.Stage object for 'stage'.")
        
        root_layer = stage.GetRootLayer()
        if not root_layer:
            logger.error("Stage does not have a root layer.")
            return False

        try:
            # Validate and prepare the raw input
            prepared_metadata = self.validate_and_prepare_metadata(metadata_input)
            
            # Write the prepared metadata to the layer
            self.write_to_layer(root_layer, prepared_metadata)
            return True
        except ValueError as ve:
            logger.error("Metadata validation failed: %s", ve)
            raise
        except Exception as e:
            logger.error("Unexpected error during metadata writing: %s", e)
            return False
