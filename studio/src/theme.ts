import { createTheme } from '@mui/material/styles';

export const studioTheme = createTheme({
  palette: {
    mode: 'dark',
    primary: {
      main: '#e5a044',
      light: '#f0bc72',
      dark: '#b77722',
    },
    secondary: {
      main: '#6ea8fe',
    },
    background: {
      default: '#0f1116',
      paper: '#161a22',
    },
    divider: '#252b37',
    text: {
      primary: '#e8ecf3',
      secondary: '#9aa4b5',
    },
  },
  typography: {
    fontFamily:
      '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
    fontSize: 13,
    h6: {
      fontWeight: 600,
      letterSpacing: '-0.01em',
    },
    subtitle2: {
      fontWeight: 600,
      letterSpacing: '0.02em',
      textTransform: 'uppercase',
      fontSize: '0.72rem',
    },
  },
  shape: {
    borderRadius: 6,
  },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        body: {
          scrollbarColor: '#2d3544 #0f1116',
        },
        '*::-webkit-scrollbar': {
          width: 7,
          height: 7,
        },
        '*::-webkit-scrollbar-track': {
          background: '#11141b',
        },
        '*::-webkit-scrollbar-thumb': {
          backgroundColor: '#2d3544',
          borderRadius: 4,
        },
        '*::-webkit-scrollbar-thumb:hover': {
          backgroundColor: '#3f4a5f',
        },
      },
    },
    MuiDialog: {
      defaultProps: {
        transitionDuration: 0,
      },
      styleOverrides: {
        paper: {
          backgroundColor: '#161a22',
          backgroundImage: 'none',
          border: '1px solid #303847',
          opacity: 1,
        },
      },
    },
    MuiBackdrop: {
      styleOverrides: {
        root: {
          backgroundColor: 'rgba(7, 9, 13, 0.78)',
        },
      },
    },
    MuiPaper: {
      defaultProps: {
        elevation: 0,
      },
      styleOverrides: {
        root: {
          backgroundImage: 'none',
          border: '1px solid #252b37',
        },
      },
    },
    MuiButton: {
      defaultProps: {
        size: 'small',
      },
      styleOverrides: {
        root: {
          textTransform: 'none',
          fontWeight: 500,
        },
      },
    },
    MuiTextField: {
      defaultProps: {
        size: 'small',
      },
    },
    MuiSelect: {
      defaultProps: {
        size: 'small',
      },
    },
    MuiChip: {
      defaultProps: {
        size: 'small',
      },
    },
  },
});
