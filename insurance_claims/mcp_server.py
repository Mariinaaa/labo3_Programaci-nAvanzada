from fastmcp import FastMCP

from insurance_claims.data_tools import InsuranceData

mcp = FastMCP("Aseguradora Norte - Gestión de siniestros")
data = InsuranceData()


@mcp.tool()
def consultar_poliza(id_poliza: str) -> dict:
    """Consulta producto y estado de una póliza por su identificador."""
    return data.find_policy(id_poliza)


@mcp.tool()
def consultar_historial(id_asegurado: str) -> dict:
    """Devuelve los siniestros históricos de un asegurado."""
    return data.claim_history(id_asegurado)


@mcp.tool()
def validar_importe(categoria: str, concepto: str, importe_eur: float) -> dict:
    """Compara un importe reclamado con el rango orientativo del tarifario."""
    return data.check_tariff(categoria, concepto, importe_eur)


if __name__ == "__main__":
    mcp.run()
