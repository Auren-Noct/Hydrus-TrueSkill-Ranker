from services.database_cleaner import purge_database

if __name__ == "__main__":
    print("=== INICIANDO SANEAMIENTO DE BASE DE DATOS ===")
    purge_database()
    print("=== MANTENIMIENTO FINALIZADO CON ÉXITO ===")
