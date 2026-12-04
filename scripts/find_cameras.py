
import cv2

def main():
    print("=" * 55)
    print("AULA-ALERT | BUSCADOR DE CAMARAS")
    print("=" * 55)

    backends = [
        ("DSHOW", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF)
    ]

    found = []

    for backend_name, backend in backends:
        print(f"\nProbando backend: {backend_name}")

        for index in range(10):
            camera = cv2.VideoCapture(index, backend)

            if camera.isOpened():
                success, frame = camera.read()

                if success and frame is not None:
                    height, width = frame.shape[:2]

                    print(
                        f"[DISPONIBLE] Índice={index} | "
                        f"Backend={backend_name} | "
                        f"Resolución={width}x{height}"
                    )

                    found.append((index, backend_name))

                camera.release()
            else:
                camera.release()

    print("\n" + "=" * 55)

    if found:
        print("CAMARAS ENCONTRADAS:")
        for index, backend in found:
            print(f"Índice {index} - {backend}")
    else:
        print("No se encontraron cámaras disponibles.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
