{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
{% for item in methods if item != "__init__" and item not in inherited_members %}

   .. automethod:: {{ item }}
{%- endfor %}
