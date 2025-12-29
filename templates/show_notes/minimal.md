{# Minimal Show Notes Template #}
{# Variables: title, description, duration #}

# {{ title }}

{{ description | default("Episode description.") }}

{% if duration %}**Duration:** {{ duration }}{% endif %}
